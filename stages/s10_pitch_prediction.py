import hashlib
from collections import defaultdict

import numpy as np
import pandas as pd

from .common import AGES, CORPORA, LANGS, load_tokens, log, write_csv
from .common import RESULTS as RESULTS_ROOT

RESULTS = RESULTS_ROOT / "prediction"


def pitch_features_for_speakers(df: pd.DataFrame, lang: str):
    import parselmouth

    feats = []
    by_speaker = defaultdict(list)
    for speaker, clip in (
        df[["speaker", "clip"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        by_speaker[speaker].append(clip)
    for idx, (speaker, clips) in enumerate(sorted(by_speaker.items()), start=1):
        selected = sorted(
            set(clips), key=lambda c: hashlib.sha256(f"{lang}|{speaker}|{c}".encode()).hexdigest()
        )[:2]
        per_clip = []
        for clip in selected:
            wav = CORPORA / lang / speaker / f"{clip}.wav"
            try:
                snd = parselmouth.Sound(str(wav))
                pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
                f0 = pitch.selected_array["frequency"].astype(float)
                voiced = f0[f0 > 0]
                if len(voiced):
                    p25, p50, p75 = np.percentile(voiced, [25, 50, 75])
                    per_clip.append(
                        {
                            "f0_log_median": float(np.log(p50)),
                            "f0_log_iqr": float(np.log(max(p75, 1) / max(p25, 1))),
                            "f0_voiced_fraction": float(len(voiced) / max(1, len(f0))),
                        }
                    )
            except Exception:
                continue
        feats.append(
            {
                "speaker": speaker,
                "f0_log_median": np.mean([r["f0_log_median"] for r in per_clip])
                if per_clip
                else np.nan,
                "f0_log_iqr": np.mean([r["f0_log_iqr"] for r in per_clip]) if per_clip else np.nan,
                "f0_voiced_fraction": np.mean([r["f0_voiced_fraction"] for r in per_clip])
                if per_clip
                else np.nan,
                "pitch_clips": len(per_clip),
            }
        )
        if idx % 500 == 0:
            log(f"pitch_progress language={lang} speakers={idx}/{len(by_speaker)}")
    return pd.DataFrame(feats)


def prediction_with_pitch(df: pd.DataFrame, pitch_df: pd.DataFrame, lang: str):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    d = df.copy()
    d["log_duration"] = np.log(d.duration_ms.clip(lower=1))
    clip_features = d.groupby(["speaker", "clip"], as_index=False).agg(
        clip_log_duration=("log_duration", "mean"), clip_vowel_rate=("vowel_rate", "mean")
    )
    features = clip_features.groupby("speaker").agg(
        vowel_mean_log_ms=("clip_log_duration", "mean"),
        vowel_sd_log_ms=("clip_log_duration", "std"),
        vowel_median_log_ms=("clip_log_duration", "median"),
        gross_vowel_rate=("clip_vowel_rate", "mean"),
    )
    meta = d.groupby("speaker").agg(
        age=("age", lambda x: x.mode().iloc[0]),
        gender=("gender", lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown"),
    )
    features = features.join(meta).join(pitch_df.set_index("speaker"), how="left")
    support = d.groupby("phone").speaker.nunique()
    supported = sorted(support[support >= 25].index.astype(str))
    phone = (
        d[d.phone.isin(supported)]
        .groupby(["speaker", "phone"])
        .log_duration.mean()
        .unstack("phone")
    )
    if not phone.empty:
        phone.columns = [f"phone_logdur_{c}" for c in phone.columns]
        features = features.join(phone)
    features["gender"] = features.gender.fillna("unknown").astype(str)
    features = features.replace([np.inf, -np.inf], np.nan).dropna(subset=["age"])
    counts = features.age.value_counts()
    if len(counts) < 2 or int(counts.min()) < 10:
        return [], [{"language": lang, "status": "insufficient age-bin support"}]
    pitch_cols = ["f0_log_median", "f0_log_iqr", "f0_voiced_fraction"]
    timing_cols = [c for c in features if c.startswith("vowel_") or c.startswith("phone_logdur_")]
    sets = [
        ("gender_rate_baseline", ["gross_vowel_rate"]),
        ("gender_rate_pitch", ["gross_vowel_rate"] + pitch_cols),
        ("gender_rate_pitch_plus_vowel_timing", ["gross_vowel_rate"] + pitch_cols + timing_cols),
    ]
    y = features.age.to_numpy()
    age_order = {age: i for i, age in enumerate(AGES)}
    rows = []
    seeds = [17, 43, 101, 2026, 8675309]
    for model_name, numeric_cols in sets:
        transformer = ColumnTransformer(
            [
                (
                    "numeric",
                    Pipeline(
                        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                    ),
                    numeric_cols,
                ),
                (
                    "gender",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    ["gender"],
                ),
            ]
        )
        estimator = Pipeline(
            [
                ("features", transformer),
                ("model", LogisticRegression(C=0.2, max_iter=2000, class_weight="balanced")),
            ]
        )
        for repeat, seed in enumerate(seeds, start=1):
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for fold, (train, test) in enumerate(splitter.split(features, y), start=1):
                estimator.fit(features.iloc[train], y[train])
                pred = estimator.predict(features.iloc[test])
                yord = np.array([age_order[v] for v in y[test]])
                pord = np.array([age_order[v] for v in pred])
                rows.append(
                    {
                        "language": lang,
                        "model": model_name,
                        "repeat": repeat,
                        "fold": fold,
                        "test_speakers": len(test),
                        "balanced_accuracy": balanced_accuracy_score(y[test], pred),
                        "macro_f1": f1_score(y[test], pred, average="macro", zero_division=0),
                        "ordinal_age_bin_mae": mean_absolute_error(yord, pord),
                    }
                )
    fold_frame = pd.DataFrame(rows)
    summaries = []
    for name, group in fold_frame.groupby("model"):
        summaries.append(
            {
                "language": lang,
                "model": name,
                "speakers": len(features),
                "speakers_with_pitch": int(features.f0_log_median.notna().sum()),
                "pitch_clips_per_speaker": "up to 2",
                "balanced_accuracy_mean": group.balanced_accuracy.mean(),
                "balanced_accuracy_sd": group.balanced_accuracy.std(ddof=1),
                "macro_f1_mean": group.macro_f1.mean(),
                "ordinal_age_bin_mae_mean": group.ordinal_age_bin_mae.mean(),
                "status": "ok",
            }
        )
    wide = fold_frame.pivot(index=["repeat", "fold"], columns="model", values="balanced_accuracy")
    for left, right, label in [
        ("gender_rate_baseline", "gender_rate_pitch", "pitch_minus_baseline"),
        ("gender_rate_pitch", "gender_rate_pitch_plus_vowel_timing", "timing_minus_pitch"),
    ]:
        delta = wide[right] - wide[left]
        summaries.append(
            {
                "language": lang,
                "model": label,
                "speakers": len(features),
                "speakers_with_pitch": int(features.f0_log_median.notna().sum()),
                "pitch_clips_per_speaker": "up to 2",
                "balanced_accuracy_mean": delta.mean(),
                "balanced_accuracy_sd": delta.std(ddof=1),
                "macro_f1_mean": np.nan,
                "ordinal_age_bin_mae_mean": np.nan,
                "status": "paired fold difference",
            }
        )
    return rows, summaries


def main(args):
    folds, summaries = [], []
    for lang in LANGS:
        tokens = load_tokens(lang)
        pitch = pitch_features_for_speakers(tokens, lang)
        fold_rows, summary = prediction_with_pitch(tokens, pitch, lang)
        folds.extend(fold_rows)
        summaries.extend(summary)
    write_csv(RESULTS / "pitch_folds.csv", folds)
    write_csv(RESULTS / "pitch_summary.csv", summaries)
