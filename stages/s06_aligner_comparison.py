import hashlib
import json

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .common import (
    ALIGNED,
    CORPORA,
    LANGS,
    log,
    normalize_binary_gender,
    read_manifest,
    write_csv,
)
from .common import MATCHED as OUT
from .common import RESULTS as RESULTS_ROOT
from .s03_measure import IPA_VOWELS, is_monophthong

RESULTS = RESULTS_ROOT / "aligner_comparison"
PRESET = {"ja": "ja", "en": "en-us", "de": "de", "fr": "fr", "es": "es"}


def stable_hash(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def select_matched_pairs(lang: str, per_gender: int = 40) -> list[dict]:
    manifest = read_manifest(lang)
    by_group: dict[tuple[str, str, str], dict[str, list[dict]]] = {}
    for (speaker, clip), raw in manifest.items():
        age = raw.get("age_group", "")
        gender = normalize_binary_gender(raw.get("gender", ""))
        prompt = str(raw.get("prompt_id", ""))
        if age not in ("20s", "50s") or gender is None or not prompt:
            continue
        wav = CORPORA / lang / speaker / f"{clip}.wav"
        tg = ALIGNED / lang / speaker / f"{clip}.TextGrid"
        bucket = by_group.setdefault((prompt, gender), {"20s": [], "50s": []})
        bucket[age].append(
            {
                "language": lang,
                "speaker": speaker,
                "clip": clip,
                "age": age,
                "gender": gender,
                "prompt": prompt,
                "transcript": raw.get("transcript", ""),
                "wav": wav,
                "textgrid": tg,
            }
        )

    selected: list[dict] = []
    for gender in ("female", "male"):
        groups = []
        for (prompt, g), ages in by_group.items():
            if g == gender and ages["20s"] and ages["50s"]:
                groups.append((prompt, ages))
        groups.sort(key=lambda x: stable_hash("bfa-deep", lang, gender, x[0]))
        used_speakers: set[str] = set()
        n_pairs = 0
        for prompt, ages in groups:
            if n_pairs >= per_gender:
                break
            candidates = {}
            for age in ("20s", "50s"):
                rows = sorted(
                    ages[age],
                    key=lambda r: stable_hash(
                        "bfa-row", lang, prompt, age, r["speaker"], r["clip"]
                    ),
                )
                candidates[age] = next(
                    (
                        r
                        for r in rows
                        if r["speaker"] not in used_speakers
                        and r["wav"].is_file()
                        and r["textgrid"].is_file()
                    ),
                    None,
                )
            if candidates["20s"] is None or candidates["50s"] is None:
                continue
            pair_id = stable_hash(lang, prompt, gender)[:14]
            for age in ("20s", "50s"):
                row = dict(candidates[age])
                row["pair_id"] = pair_id
                selected.append(row)
                used_speakers.add(row["speaker"])
            n_pairs += 1
    return selected


def mfa_mean_log_duration(row: dict) -> tuple[float, int]:
    from praatio import textgrid

    tg = textgrid.openTextgrid(str(row["textgrid"]), includeEmptyIntervals=True)
    tier_name = next((n for n in tg.tierNames if n.lower() in ("phones", "phone")), None)
    if tier_name is None:
        return np.nan, 0
    vals = []
    for start, end, label in tg.getTier(tier_name).entries:
        label = str(label).strip()
        duration = (float(end) - float(start)) * 1000
        if duration > 0 and is_monophthong(label):
            vals.append(duration)
    if not vals:
        return np.nan, 0
    return float(np.mean(np.log(np.maximum(vals, 1)))), len(vals)


def run_aligner_robustness() -> None:
    import torch
    from bournemouth_aligner import BFA

    rows: list[dict] = []
    for lang in LANGS:
        selected = select_matched_pairs(lang)
        pair_count = len(selected) // 2
        genders = pd.Series([x["gender"] for x in selected]).value_counts().to_dict()
        log(
            f"ALIGNER_START language={lang} matched_pairs={pair_count} clips={len(selected)} gender_pairs={json.dumps(genders)}"
        )
        if not selected:
            continue
        aligner = BFA(
            preset=PRESET[lang],
            duration_max=15,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        for i, row in enumerate(selected, 1):
            try:
                mfa_mean, mfa_n = mfa_mean_log_duration(row)
                audio = aligner.load_audio(str(row["wav"]))
                result = aligner.process_sentence(
                    str(row.get("transcript", "")), audio, extract_embeddings=False, do_groups=False
                )
                segs = result.get("segments", [])
                phonemes = segs[0].get("phoneme_ts", []) if segs else []
                bfa_vals = []
                bfa_conf = []
                for ph in phonemes:
                    label = str(ph.get("ipa_label", "")).replace("ː", "").replace("ˑ", "")
                    duration = float(ph.get("end_ms", 0)) - float(ph.get("start_ms", 0))
                    if label in IPA_VOWELS and duration > 0:
                        bfa_vals.append(duration)
                        bfa_conf.append(float(ph.get("confidence", np.nan)))
                bfa_mean = float(np.mean(np.log(np.maximum(bfa_vals, 1)))) if bfa_vals else np.nan
                rows.append(
                    {
                        "language": lang,
                        "pair_id": row["pair_id"],
                        "speaker_key": row["speaker"],
                        "clip_key": row["clip"],
                        "prompt_id": row["prompt"],
                        "gender": row["gender"],
                        "age": row["age"],
                        "aligner": "MFA",
                        "mean_log_duration": mfa_mean,
                        "n_vowels": mfa_n,
                        "bad_alignment": False,
                        "mean_confidence": np.nan,
                    }
                )
                rows.append(
                    {
                        "language": lang,
                        "pair_id": row["pair_id"],
                        "speaker_key": row["speaker"],
                        "clip_key": row["clip"],
                        "prompt_id": row["prompt"],
                        "gender": row["gender"],
                        "age": row["age"],
                        "aligner": "BFA",
                        "mean_log_duration": bfa_mean,
                        "n_vowels": len(bfa_vals),
                        "bad_alignment": bool(
                            segs[0].get("coverage_analysis", {}).get("bad_alignment", False)
                        )
                        if segs
                        else True,
                        "mean_confidence": float(np.nanmean(bfa_conf))
                        if bfa_conf and np.isfinite(bfa_conf).any()
                        else np.nan,
                    }
                )
            except Exception as exc:
                log(
                    f"ALIGNER_FAIL language={lang} index={i}/{len(selected)} type={type(exc).__name__} detail={str(exc)[:100]}"
                )
            if i % 20 == 0 or i == len(selected):
                log(
                    f"ALIGNER_PROGRESS language={lang} clips={i}/{len(selected)} successful_rows={len(rows)}"
                )
        del aligner
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    if not rows:
        raise RuntimeError("BFA produced no matched measurements across the five languages.")
    write_csv(OUT / "private_aligner_clip_means.csv", rows)

    summarize_aligner_pairs(pd.DataFrame(rows))


def summarize_aligner_pairs(frame):
    if frame.empty:
        raise ValueError("The aligner comparison has no measurements.")

    values = []
    for lang, sub in frame.groupby("language"):
        pivot = sub.pivot_table(
            index=["pair_id", "prompt_id", "gender", "age"],
            columns="aligner",
            values="mean_log_duration",
            aggfunc="first",
        ).dropna()
        if pivot.empty or not {"MFA", "BFA"}.issubset(pivot.columns):
            continue
        pivot = pivot.reset_index()
        for method in ("MFA", "BFA"):
            wide = pivot.pivot(
                index=["pair_id", "prompt_id", "gender"], columns="age", values=method
            ).dropna()
            if not {"20s", "50s"}.issubset(wide.columns):
                continue
            for (pair_id, prompt, gender), r in wide.iterrows():
                values.append(
                    {
                        "language": lang,
                        "aligner": method,
                        "pair_id": pair_id,
                        "prompt": prompt,
                        "gender": gender,
                        "delta_log_50s_minus_20s": r["50s"] - r["20s"],
                    }
                )
        mfa = pivot.pivot(
            index=["pair_id", "prompt_id", "gender"], columns="age", values="MFA"
        ).dropna()
        bfa = pivot.pivot(
            index=["pair_id", "prompt_id", "gender"], columns="age", values="BFA"
        ).dropna()
        if {"20s", "50s"}.issubset(mfa.columns) and {"20s", "50s"}.issubset(bfa.columns):
            both = pd.DataFrame(
                {
                    "prompt": mfa.index.get_level_values("prompt_id"),
                    "mfa_delta": mfa["50s"].to_numpy() - mfa["20s"].to_numpy(),
                },
                index=mfa.index,
            ).join(
                pd.Series(
                    bfa["50s"].to_numpy() - bfa["20s"].to_numpy(), index=bfa.index, name="bfa_delta"
                ),
                how="inner",
            )
            for prompt, g in both.groupby("prompt"):
                values.append(
                    {
                        "language": lang,
                        "aligner": "BFA_minus_MFA",
                        "prompt": prompt,
                        "delta_log_50s_minus_20s": float((g.bfa_delta - g.mfa_delta).mean()),
                    }
                )

    delta_frame = pd.DataFrame(values)
    if delta_frame.empty or not {
        "language",
        "aligner",
        "prompt",
        "delta_log_50s_minus_20s",
    }.issubset(delta_frame.columns):
        raise ValueError(
            "No complete MFA/BFA pairs. Inspect private_aligner_clip_means.csv and alignment warnings."
        )
    if not delta_frame.empty:
        delta_frame.to_csv(OUT / "private_aligner_pair_deltas.csv", index=False)
        (OUT / "private_aligner_pair_deltas.csv").chmod(0o600)

    summary = []
    for (lang, method), g in delta_frame.groupby(["language", "aligner"]):
        prompt_means = g.groupby("prompt").delta_log_50s_minus_20s.mean().dropna().to_numpy()
        if len(prompt_means) < 3:
            continue
        estimate = float(prompt_means.mean())
        test = stats.ttest_1samp(prompt_means, 0)
        rng = np.random.default_rng(20261204)
        boot = np.array(
            [
                rng.choice(prompt_means, size=len(prompt_means), replace=True).mean()
                for _ in range(4000)
            ]
        )
        bad = frame[(frame.language == lang) & (frame.aligner == "BFA")].bad_alignment.mean()
        conf = frame[(frame.language == lang) & (frame.aligner == "BFA")].mean_confidence.mean()
        summary.append(
            {
                "language": lang,
                "aligner": method,
                "prompt_clusters": len(prompt_means),
                "matched_pairs": int(g.pair_id.nunique()) if "pair_id" in g else "",
                "estimate_50s_vs_20s_pct": 100 * np.expm1(estimate),
                "ci95_low_pct": 100 * np.expm1(np.quantile(boot, 0.025)),
                "ci95_high_pct": 100 * np.expm1(np.quantile(boot, 0.975)),
                "p_value_ttest_prompt_means": float(test.pvalue),
                "bfa_bad_alignment_fraction": float(bad) if method == "BFA" else np.nan,
                "bfa_mean_confidence": float(conf) if method == "BFA" else np.nan,
            }
        )
    for method in ("MFA", "BFA", "BFA_minus_MFA"):
        ix = [
            i
            for i, r in enumerate(summary)
            if r["aligner"] == method and np.isfinite(r["p_value_ttest_prompt_means"])
        ]
        if ix:
            qvals = multipletests(
                [summary[i]["p_value_ttest_prompt_means"] for i in ix], method="fdr_bh"
            )[1]
            for i, q in zip(ix, qvals):
                summary[i]["fdr_bh_within_method"] = float(q)
    write_csv(RESULTS / "aligner_comparison.csv", summary)
    log(
        f"ALIGNER_END languages={frame.language.nunique()} rows={len(frame)} output={RESULTS / 'aligner_comparison.csv'}"
    )


def main(args):
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    run_aligner_robustness()
