import csv
import math
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from .common import LANGS, load_tokens, write_csv
from .common import RESULTS as RESULTS_ROOT
from .s04_age_contrasts import random_effects_meta

OUT = RESULTS = RESULTS_ROOT / "robustness"


def fit_effect(
    df: pd.DataFrame,
    lang: str,
    target_age: str = "50s",
    duration_override=None,
    subset_col: str | None = None,
    subset_value=None,
    equal_speaker: bool = False,
    align_weight: bool = False,
):
    d = df[df.age.isin(["20s", target_age])].copy()
    if subset_col is not None:
        d = d[d[subset_col] == subset_value].copy()
    if duration_override is not None:
        d["duration_ms"] = np.asarray(duration_override)[d.index]
    d = d[d.duration_ms > 0].copy()
    if d.empty:
        return {"language": lang, "contrast": f"{target_age} vs 20s", "status": "no usable tokens"}
    shared = set(d.groupby("prompt").age.nunique().loc[lambda x: x == 2].index)
    d = d[d.prompt.isin(shared)].copy()
    speakers = {age: int(d.loc[d.age == age, "speaker"].nunique()) for age in ["20s", target_age]}
    clips = {age: int(d.loc[d.age == age, "clip"].nunique()) for age in ["20s", target_age]}
    out = {
        "language": lang,
        "contrast": f"{target_age} vs 20s",
        "shared_prompts": len(shared),
        "speakers_20s": speakers["20s"],
        "speakers_target": speakers[target_age],
        "clips_20s": clips["20s"],
        "clips_target": clips[target_age],
        "vowel_tokens": len(d),
    }
    if len(shared) < 5 or min(speakers.values()) < 25:
        out["status"] = "insufficient matched support"
        return out
    d["y"] = np.log(d.duration_ms.astype(float).clip(lower=1))
    d["age_target"] = (d.age == target_age).astype(float)
    d["vowel_rate"] = pd.to_numeric(d.vowel_rate, errors="coerce")
    d["vowel_rate"] = d.vowel_rate.fillna(d.vowel_rate.median())
    sd = d.vowel_rate.std()
    d["vowel_rate"] = (d.vowel_rate - d.vowel_rate.mean()) / (sd if sd > 0 else 1)
    d["w"] = 1.0 / d.groupby(["speaker", "clip"])["phone"].transform("size").clip(lower=1)
    if equal_speaker:
        d["w"] /= d.groupby("speaker")["clip"].transform("nunique").clip(lower=1)
    if align_weight and "alignment_probability" in d:
        d["w"] /= d.alignment_probability.clip(lower=0.1)
        d["w"] /= d.w.mean()
    x = pd.DataFrame({"age_target": d.age_target, "vowel_rate": d.vowel_rate}, index=d.index)
    x = pd.concat(
        [
            x,
            pd.get_dummies(d.phone, prefix="phone", drop_first=True, dtype=float),
            pd.get_dummies(d.gender, prefix="gender", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    sqrtw = np.sqrt(d.w.to_numpy())
    ymean = d.groupby("prompt").y.transform(lambda s: np.average(s, weights=d.loc[s.index, "w"]))
    xmean = x.groupby(d.prompt).transform(lambda s: np.average(s, weights=d.loc[s.index, "w"]))
    yw = (d.y - ymean).to_numpy() * sqrtw
    xw = (x - xmean).to_numpy(dtype=float) * sqrtw[:, None]
    keep = np.nanstd(xw, axis=0) > 1e-10
    names = list(x.columns)
    xw, names = xw[:, keep], [name for name, use in zip(names, keep) if use]
    if "age_target" not in names:
        out["status"] = "age not estimable within prompts"
        return out
    try:
        model = sm.OLS(yw, xw).fit(
            cov_type="cluster", cov_kwds={"groups": d.speaker.to_numpy(), "use_correction": True}
        )
        ix = names.index("age_target")
        beta, se = float(model.params[ix]), float(model.bse[ix])
        n, k = len(d), len(names)
        residual_df = n - k - len(shared)
        se *= math.sqrt((n - k) / residual_df) if residual_df > 0 else 1.0
        crit = float(stats.t.ppf(0.975, max(speakers["20s"] + speakers[target_age] - 2, 1)))
        p = (
            float(
                2 * stats.t.sf(abs(beta / se), max(speakers["20s"] + speakers[target_age] - 2, 1))
            )
            if se
            else np.nan
        )
        out.update(
            {
                "estimate_log": beta,
                "se_log": se,
                "change_pct": 100 * np.expm1(beta),
                "ci95_low_pct": 100 * np.expm1(beta - crit * se),
                "ci95_high_pct": 100 * np.expm1(beta + crit * se),
                "p_value": p,
                "status": "ok",
            }
        )
        return out
    except Exception as exc:
        out["status"] = f"model error: {type(exc).__name__}"
        return out


def simulate_boundary_sensitivity(df, lang, reps=25):
    rows = []
    orig = df.duration_ms.to_numpy(dtype=float)
    for bound_ms in (10, 20):
        for rep in range(reps):
            rng = np.random.default_rng(20261203 + bound_ms * 1000 + rep)
            onset_err = rng.uniform(-bound_ms, bound_ms, size=len(df))
            offset_err = rng.uniform(-bound_ms, bound_ms, size=len(df))
            adjusted = np.maximum(10.0, orig + offset_err - onset_err)
            fit = fit_effect(df, lang, "50s", duration_override=adjusted)
            rows.append(
                {
                    "language": lang,
                    "scenario": f"independent_boundary_jitter_pm{bound_ms}ms",
                    "replicate": rep + 1,
                    **fit,
                }
            )
    for systematic_ms in (5, 10, 20):
        adjusted = orig.copy()
        is_old = df.age.to_numpy() == "50s"
        is_ref = df.age.to_numpy() == "20s"
        adjusted[is_old] = np.maximum(10.0, adjusted[is_old] - systematic_ms)
        adjusted[is_ref] = adjusted[is_ref] + systematic_ms
        fit = fit_effect(df, lang, "50s", duration_override=adjusted)
        rows.append(
            {
                "language": lang,
                "scenario": f"adverse_age_differential_duration_bias_{systematic_ms}ms_each",
                "replicate": 0,
                **fit,
            }
        )
    return rows


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def bh_q(rows: list[dict[str, str]]) -> dict[int, float]:
    valid = []
    for i, row in enumerate(rows):
        try:
            p = float(row.get("p_value", ""))
        except (TypeError, ValueError):
            continue
        if row.get("status") == "ok" and 0 <= p <= 1:
            valid.append((p, i))
    valid.sort()
    m = len(valid)
    q = {}
    running = 1.0
    for rank in range(m, 0, -1):
        p, index = valid[rank - 1]
        running = min(running, p * m / rank)
        q[index] = running
    return q


def write(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def summarize_checks() -> None:
    family_specs = [
        ("gender", "gender_stratified_effects.csv", "gender"),
        ("vowel_length", "vowel_length_effects.csv", "vowel_type"),
        ("word_position", "word_position_effects.csv", "position"),
    ]
    adjusted = []
    for family, filename, label_col in family_specs:
        data = read(filename)
        q = bh_q(data)
        for i, row in enumerate(data):
            adjusted.append(
                {
                    "family": family,
                    "language": row.get("language", ""),
                    "subgroup": row.get(label_col, ""),
                    "contrast": row.get("contrast", "50s vs 20s"),
                    "change_pct": row.get("change_pct", ""),
                    "ci95_low_pct": row.get("ci95_low_pct", ""),
                    "ci95_high_pct": row.get("ci95_high_pct", ""),
                    "p_value": row.get("p_value", ""),
                    "fdr_q_value_within_family": f"{q[i]:.8g}" if i in q else "",
                    "tests_in_family": sum(1 for _ in q),
                    "status": row.get("status", ""),
                }
            )
    write("subgroup_fdr.csv", adjusted)

    data = read("boundary_sensitivity.csv")
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in data:
        if row.get("scenario", "").startswith("independent_boundary_jitter"):
            groups[(row["scenario"], row["language"])].append(row)
    summaries = []
    for (scenario, language), rows in sorted(groups.items()):
        effects = sorted(float(r["change_pct"]) for r in rows if r.get("change_pct"))
        pvals = [float(r["p_value"]) for r in rows if r.get("p_value")]
        if not effects:
            continue

        def quantile(q: float) -> float:
            return effects[round((len(effects) - 1) * q)]

        summaries.append(
            {
                "scenario": scenario,
                "language": language,
                "replicates": len(effects),
                "median_change_pct": f"{quantile(0.5):.5f}",
                "p05_change_pct": f"{quantile(0.05):.5f}",
                "p95_change_pct": f"{quantile(0.95):.5f}",
                "min_change_pct": f"{effects[0]:.5f}",
                "max_change_pct": f"{effects[-1]:.5f}",
                "fraction_positive": f"{sum(v > 0 for v in effects) / len(effects):.5f}",
                "fraction_p_below_05": f"{sum(v < 0.05 for v in pvals) / len(pvals):.5f}"
                if pvals
                else "",
            }
        )
    write("boundary_sensitivity_summary.csv", summaries)


def main(args):
    all_coverage_effects, all_gender, all_length, all_position, all_jitter = [], [], [], [], []
    for lang in LANGS:
        df = load_tokens(lang)
        # boundary uncertainty
        all_jitter.extend(simulate_boundary_sensitivity(df, lang))

        for mode, equal, ipw in [
            ("current_clip_equal_weights", False, False),
            ("equal_total_weight_per_speaker", True, False),
            ("inverse_alignment_coverage_weighted", False, True),
            ("speaker_equal_plus_alignment_weighted", True, True),
        ]:
            fit = fit_effect(df, lang, "50s", equal_speaker=equal, align_weight=ipw)
            all_coverage_effects.append({"language": lang, "weighting": mode, **fit})

        # gge effects within reported gender groups
        for gender in ("Female/feminine", "Male/masculine"):
            fit = fit_effect(df[df.gender == gender], lang, "50s")
            all_gender.append({"gender": gender, **fit})

        # MFA marked vs unmarked
        for marked, label in ((False, "unmarked"), (True, "length_marked")):
            subset = df[df.length_marked == marked]
            fit = fit_effect(subset, lang, "50s")
            all_length.append(
                {
                    "vowel_type": label,
                    "tokens_20s": int((subset.age == "20s").sum()),
                    "tokens_50s": int((subset.age == "50s").sum()),
                    **fit,
                }
            )

        for col, val, label in (
            ("word_position", "word_final", "word_final"),
            ("word_position", "word_initial", "word_initial"),
            ("phrase_final", True, "last_vowel_in_utterance"),
            ("phrase_final", False, "nonfinal_vowel_in_utterance"),
        ):
            subset = df[df[col] == val]
            fit = fit_effect(subset, lang, "50s")
            all_position.append(
                {
                    "position": label,
                    "tokens_20s": int((subset.age == "20s").sum()),
                    "tokens_50s": int((subset.age == "50s").sum()),
                    **fit,
                }
            )

    for scenario in sorted({r["scenario"] for r in all_jitter if r["replicate"] > 0}):
        reps = sorted({r["replicate"] for r in all_jitter if r["scenario"] == scenario})
        for rep in reps:
            fits = [
                r
                for r in all_jitter
                if r["scenario"] == scenario and r["replicate"] == rep and r.get("status") == "ok"
            ]
            meta = random_effects_meta(fits)
            if meta:
                all_jitter.append(
                    {"language": "pooled", "scenario": scenario, "replicate": rep, **meta}
                )

    write_csv(OUT / "boundary_sensitivity.csv", all_jitter)
    write_csv(OUT / "coverage_weighting_effects.csv", all_coverage_effects)
    write_csv(OUT / "gender_stratified_effects.csv", all_gender)
    write_csv(OUT / "vowel_length_effects.csv", all_length)
    write_csv(OUT / "word_position_effects.csv", all_position)

    pooled = []
    for mode in dict.fromkeys(r["weighting"] for r in all_coverage_effects):
        estimate = random_effects_meta([r for r in all_coverage_effects if r["weighting"] == mode])
        if estimate is not None:
            pooled.append({"weighting": mode, **estimate})
    write_csv(OUT / "pooled_weighting.csv", pooled)
    summarize_checks()
