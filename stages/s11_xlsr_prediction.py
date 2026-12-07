import hashlib
import json
import math

import numpy as np
import pandas as pd

from .common import AGE_RANK as AGE_IDX
from .common import (
    AGES,
    CORPORA,
    LANGS,
    PRIVATE,
    load_tokens,
    log,
    read_manifest,
    write_csv,
)
from .common import RESULTS as RESULTS_ROOT

RESULTS = RESULTS_ROOT / "prediction"
PRIVATE_EMBEDDINGS = PRIVATE / "embeddings"
MODEL_ID = "facebook/wav2vec2-xls-r-300m"


def metadata_features(train, test, timing_columns, use_timing):
    # fit each transformation on the training speakers
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    train_parts, test_parts = [], []
    if use_timing:
        imputer = SimpleImputer(strategy="median").fit(train[timing_columns])
        train_timing = imputer.transform(train[timing_columns])
        scaler = StandardScaler().fit(train_timing)
        train_parts.append(scaler.transform(train_timing))
        test_parts.append(scaler.transform(imputer.transform(test[timing_columns])))
    train_gender = train[["gender"]].fillna("unknown").astype(str)
    test_gender = test[["gender"]].fillna("unknown").astype(str)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train_gender)
    train_parts.append(encoder.transform(train_gender))
    test_parts.append(encoder.transform(test_gender))
    return np.concatenate(train_parts, axis=1), np.concatenate(test_parts, axis=1)


def evaluate_embeddings(lang, X, em):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    numcols = ["vowel_logmean", "vowel_logsd", "vowel_logmedian", "vowel_rate"]
    model_sets = [
        ("gender_only", False, False),
        ("gender_plus_vowel_timing", False, True),
        ("xlsr_plus_gender", True, False),
        ("xlsr_plus_gender_plus_vowel_timing", True, True),
    ]
    seeds = [17, 43, 2026]
    folds = []
    for rep, seed in enumerate(seeds, 1):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(np.zeros(len(em)), em.age), 1):
            for name, use_emb, use_timing in model_sets:
                train_meta, test_meta = metadata_features(
                    em.iloc[tr], em.iloc[te], numcols, use_timing
                )
                xtr, xte = train_meta, test_meta
                if use_emb:
                    scaler = StandardScaler().fit(X[tr])
                    xtr = np.concatenate([scaler.transform(X[tr]), train_meta], axis=1)
                    xte = np.concatenate([scaler.transform(X[te]), test_meta], axis=1)
                clf = LogisticRegression(
                    C=0.1, max_iter=700, class_weight="balanced", solver="lbfgs"
                )
                clf.fit(xtr, em.age.to_numpy()[tr])
                pred = clf.predict(xte)
                yord = np.array([AGE_IDX[a] for a in em.age.to_numpy()[te]])
                pord = np.array([AGE_IDX[a] for a in pred])
                folds.append(
                    {
                        "language": lang,
                        "model": name,
                        "repeat": rep,
                        "fold": fold,
                        "test_speakers": len(te),
                        "balanced_accuracy": balanced_accuracy_score(em.age.to_numpy()[te], pred),
                        "macro_f1": f1_score(
                            em.age.to_numpy()[te], pred, average="macro", zero_division=0
                        ),
                        "ordinal_age_bin_mae": mean_absolute_error(yord, pord),
                    }
                )
        log(f"XLSR_CV lang={lang} repeat={rep} complete")
    summaries = []
    fs = pd.DataFrame(folds)
    for name, g in fs.groupby("model"):
        summaries.append(
            {
                "language": lang,
                "model": name,
                "speakers": len(em),
                "embedding_dim": X.shape[1],
                "balanced_accuracy_mean": g.balanced_accuracy.mean(),
                "balanced_accuracy_sd": g.balanced_accuracy.std(ddof=1),
                "macro_f1_mean": g.macro_f1.mean(),
                "ordinal_age_bin_mae_mean": g.ordinal_age_bin_mae.mean(),
            }
        )
    w = fs.pivot(index=["repeat", "fold"], columns="model", values="balanced_accuracy")
    for right, left, label in [
        ("xlsr_plus_gender_plus_vowel_timing", "xlsr_plus_gender", "timing_gain_on_xlsr"),
        ("gender_plus_vowel_timing", "gender_only", "timing_gain_nonembedding"),
    ]:
        diff = w[right] - w[left]
        summaries.append(
            {
                "language": lang,
                "model": label,
                "speakers": len(em),
                "embedding_dim": X.shape[1],
                "balanced_accuracy_mean": diff.mean(),
                "balanced_accuracy_sd": diff.std(ddof=1),
                "macro_f1_mean": np.nan,
                "ordinal_age_bin_mae_mean": np.nan,
            }
        )
    return folds, summaries


def run_xlsr_ablation():
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import AutoFeatureExtractor, AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for XLS-R embedding extraction")
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval().cuda()
    model.half()
    PRIVATE_EMBEDDINGS.mkdir(mode=0o700, parents=True, exist_ok=True)
    emb_summ = []
    fold_rows = []
    for lang in LANGS:
        d = load_tokens(lang)
        if d.empty:
            continue
        d["logdur"] = np.log(d.duration_ms.clip(lower=1))
        feat = (
            d.groupby("speaker")
            .agg(
                vowel_logmean=("logdur", "mean"),
                vowel_logsd=("logdur", "std"),
                vowel_logmedian=("logdur", "median"),
                vowel_rate=("vowel_rate", "mean"),
                age=("age", lambda x: x.mode().iloc[0]),
                gender=("gender", lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown"),
            )
            .reset_index()
        )
        manifest = read_manifest(lang)
        candidates = []
        for (speaker, clip), row in manifest.items():
            if row["age_group"] not in AGES:
                continue
            candidates.append((speaker, clip, row["age_group"], row.get("gender", "unknown")))
        # One deterministic audio clip per speaker, capped at 300 per age bin for a balanced, feasible ablation.
        byage = {a: {} for a in AGES}
        for sp, cl, age, gender in candidates:
            # Keep one clip per speaker, choosing it deterministically.
            old = byage[age].get(sp)
            cand = (sp, cl, age, gender)
            if old is None or cl < old[1]:
                byage[age][sp] = cand
        chosen = []
        for age in AGES:
            opts = sorted(
                byage[age].values(),
                key=lambda x: hashlib.sha256(("xlsr|" + lang + "|" + x[0]).encode()).hexdigest(),
            )[:300]
            chosen.extend(opts)
        log(
            f"XLSR_EMBED_START lang={lang} speakers={len(chosen)} by_age="
            + json.dumps({a: sum(x[2] == a for x in chosen) for a in AGES})
        )
        vectors = []
        meta = []
        batch = []
        batch_meta = []

        def encode_batch(waves, metas):
            inputs = extractor(waves, sampling_rate=16000, return_tensors="pt", padding=True)
            vals = inputs.input_values.cuda().half()
            am = inputs.attention_mask.cuda() if "attention_mask" in inputs else None
            with torch.inference_mode():
                output = model(input_values=vals, attention_mask=am).last_hidden_state
                if am is not None:
                    mask = (
                        model._get_feature_vector_attention_mask(output.shape[1], am)
                        .to(output.dtype)
                        .unsqueeze(-1)
                    )
                    pooled = (output * mask).sum(1) / mask.sum(1).clamp_min(1)
                else:
                    pooled = output.mean(1)
            vectors.extend(pooled.float().cpu().numpy())
            meta.extend(metas)

        for n, (sp, cl, age, gender) in enumerate(chosen, 1):
            wav = CORPORA / lang / sp / f"{cl}.wav"
            try:
                audio, sr = sf.read(str(wav), dtype="float32", always_2d=False)
                if audio.ndim == 2:
                    audio = audio.mean(axis=1)
                if sr != 16000:
                    audio = resample_poly(
                        audio, 16000 // math.gcd(sr, 16000), sr // math.gcd(sr, 16000)
                    ).astype("float32")
                if len(audio) > 16000 * 15:
                    audio = audio[: 16000 * 15]
                if len(audio) < 1600:
                    continue
                batch.append(audio)
                batch_meta.append((sp, cl, age, gender))
            except (OSError, RuntimeError, ValueError) as exc:
                log(f"XLSR_AUDIO_FAIL lang={lang} clip={cl} {type(exc).__name__}")
                continue
            if len(batch) >= 8:
                encode_batch(batch, batch_meta)
                batch, batch_meta = [], []
            if n % 250 == 0:
                log(f"XLSR_PROGRESS lang={lang} {n}/{len(chosen)}")
        if batch:
            encode_batch(batch, batch_meta)
        X = np.asarray(vectors, dtype=np.float32)
        em = pd.DataFrame(meta, columns=["speaker", "clip", "age", "gender"])
        # Features and labels are speaker-level; no clip from a test speaker appears in training.
        fe = feat.set_index("speaker").reindex(em.speaker).reset_index()
        em = em.reset_index(drop=True).join(
            fe.drop(columns=["speaker", "age", "gender"], errors="ignore")
        )
        ok = em.age.isin(AGES).to_numpy()
        em = em.loc[ok].reset_index(drop=True)
        X = X[ok]
        np.savez_compressed(
            PRIVATE_EMBEDDINGS / f"{lang}_xlsr_private.npz",
            embedding=X,
            speaker=em.speaker.to_numpy(),
            age=em.age.to_numpy(),
        )
        (PRIVATE_EMBEDDINGS / f"{lang}_xlsr_private.npz").chmod(0o600)

        folds, summaries = evaluate_embeddings(lang, X, em)
        fold_rows.extend(folds)
        emb_summ.extend(summaries)
        log(f"XLSR_DONE lang={lang} speakers={len(em)}")
    write_csv(RESULTS / "xlsr_summary.csv", emb_summ)
    write_csv(RESULTS / "xlsr_folds.csv", fold_rows)


def main(args):
    run_xlsr_ablation()
