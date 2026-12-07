from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .common import ALIGNED, LANGS, MATCHED, PRIVATE, log, write_csv
from .common import RESULTS as RESULTS_ROOT
from .s03_measure import IPA_VOWELS, is_monophthong

OUT = PRIVATE / "vowels_and_consonants"
RESULTS = RESULTS_ROOT / "vowels_and_consonants"


def is_silence(label: str) -> bool:
    x = str(label).strip().lower()
    return x in {"", "sil", "sp", "spn", "pau", "h#", "<eps>", "silence", "silb"}


def is_vocalic_phone(label: str) -> bool:
    x = str(label).strip().lower()
    if is_silence(x):
        return False
    x = x.rstrip("012")
    # keeps diphthongs out of consonants
    return is_monophthong(x) or any(ch in IPA_VOWELS for ch in x)


def extract_consonant_mean(path: Path) -> tuple[float, int]:
    from praatio import textgrid

    tg = textgrid.openTextgrid(str(path), includeEmptyIntervals=True)
    tier_name = next((n for n in tg.tierNames if n.lower() in ("phones", "phone")), None)
    if tier_name is None:
        return np.nan, 0
    vals = []
    for start, end, label in tg.getTier(tier_name).entries:
        label = str(label).strip()
        dur = (float(end) - float(start)) * 1000.0
        if dur > 0 and not is_silence(label) and not is_vocalic_phone(label):
            vals.append(dur)
    if not vals:
        return np.nan, 0
    return float(np.mean(np.log(np.maximum(vals, 1.0)))), len(vals)


def prompt_bootstrap(values: pd.Series, reps: int = 4000):
    a = values.dropna().to_numpy(float)
    rng = np.random.default_rng(20261204)
    boot = np.array([rng.choice(a, size=len(a), replace=True).mean() for _ in range(reps)])
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def run_vowel_consonant_specificity():
    source = MATCHED / "private_aligner_clip_means.csv"
    frame = pd.read_csv(source)
    frame = frame[(frame.aligner == "MFA") & frame.age.isin(["20s", "50s"])].copy()
    rows = []
    for lang in LANGS:
        d = frame[frame.language == lang].copy()
        clips = d[
            [
                "speaker_key",
                "clip_key",
                "pair_id",
                "prompt_id",
                "gender",
                "age",
                "mean_log_duration",
                "n_vowels",
            ]
        ].drop_duplicates(["speaker_key", "clip_key"])
        log(f"CONSONANT_START language={lang} clips={len(clips)}")
        values = []
        for i, r in enumerate(clips.itertuples(index=False), 1):
            tg = ALIGNED / lang / r.speaker_key / f"{r.clip_key}.TextGrid"
            try:
                mean_log_c, n_c = extract_consonant_mean(tg)
                values.append(
                    {
                        "language": lang,
                        "pair_id": r.pair_id,
                        "prompt": r.prompt_id,
                        "gender": r.gender,
                        "age": r.age,
                        "speaker": r.speaker_key,
                        "clip": r.clip_key,
                        "vowel_mean_log": float(r.mean_log_duration),
                        "consonant_mean_log": mean_log_c,
                        "n_vowels": int(r.n_vowels),
                        "n_consonants": n_c,
                    }
                )
            except Exception as exc:
                log(f"CONSONANT_FAIL language={lang} type={type(exc).__name__}")
            if i % 50 == 0 or i == len(clips):
                log(f"CONSONANT_PROGRESS language={lang} clips={i}/{len(clips)}")
        if not values:
            continue
        pd.DataFrame(values).to_csv(OUT / f"private_{lang}_vowel_consonant_clips.csv", index=False)
        (OUT / f"private_{lang}_vowel_consonant_clips.csv").chmod(0o600)
        v = pd.DataFrame(values)
        wide = v.pivot_table(
            index=["pair_id", "prompt", "gender"],
            columns="age",
            values=["vowel_mean_log", "consonant_mean_log"],
            aggfunc="first",
        ).dropna()
        if wide.empty:
            continue
        pair_rows = []
        for (pair_id, prompt, gender), r in wide.iterrows():
            dv = float(r[("vowel_mean_log", "50s")] - r[("vowel_mean_log", "20s")])
            dc = float(r[("consonant_mean_log", "50s")] - r[("consonant_mean_log", "20s")])
            pair_rows.append(
                {
                    "pair_id": pair_id,
                    "prompt": prompt,
                    "gender": gender,
                    "vowel_delta": dv,
                    "consonant_delta": dc,
                    "vowel_minus_consonant": dv - dc,
                }
            )
        pf = pd.DataFrame(pair_rows)
        for outcome, name in (
            ("vowel_delta", "vowel"),
            ("consonant_delta", "consonant"),
            ("vowel_minus_consonant", "vowel_specific_difference"),
        ):
            prompt_values = pf.groupby("prompt")[outcome].mean()
            lo, hi = prompt_bootstrap(prompt_values)
            test = stats.ttest_1samp(prompt_values.to_numpy(float), 0)
            rows.append(
                {
                    "language": lang,
                    "outcome": name,
                    "matched_prompt_gender_pairs": int(len(pf)),
                    "prompt_clusters": int(prompt_values.size),
                    "estimate_pct_50s_vs_20s": float(100 * np.expm1(prompt_values.mean())),
                    "ci95_low_pct": float(100 * np.expm1(lo)),
                    "ci95_high_pct": float(100 * np.expm1(hi)),
                    "p_value": float(test.pvalue),
                }
            )
        log(f"CONSONANT_DONE language={lang} pairs={len(pf)} prompts={pf.prompt.nunique()}")
    # correct the vowel vs consonant relative difference tests
    ix = [i for i, r in enumerate(rows) if r["outcome"] == "vowel_specific_difference"]
    if ix:
        q = multipletests([rows[i]["p_value"] for i in ix], method="fdr_bh")[1]
        for i, value in zip(ix, q):
            rows[i]["fdr_bh_across_languages"] = float(value)
    write_csv(RESULTS / "vowel_consonant_specificity.csv", rows)


def main(args):
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    run_vowel_consonant_specificity()
