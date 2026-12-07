import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .common import LANGS, load_tokens
from .common import RESULTS as RESULTS_ROOT

RESULTS = RESULTS_ROOT / "age_contrasts"


def fit_prompt_controlled(
    records: list[dict], lang: str, target_age: str, include_vowel_rate: bool = True
):
    d = pd.DataFrame(records)
    d = d[d.age.isin(["20s", target_age])].copy()
    counts = d.groupby("prompt").age.nunique()
    shared = set(counts[counts == 2].index)
    d = d[d.prompt.isin(shared)].copy()
    speakers_by_age = {
        age: int(d.loc[d.age == age, "speaker"].nunique()) for age in ["20s", target_age]
    }
    clips_by_age = {age: int(d.loc[d.age == age, "clip"].nunique()) for age in ["20s", target_age]}
    if len(shared) < 5 or min(speakers_by_age.values()) < 25:
        return {
            "language": lang,
            "contrast": f"{target_age} vs 20s",
            "shared_prompts": len(shared),
            "speakers_20s": speakers_by_age["20s"],
            "speakers_target": speakers_by_age[target_age],
            "clips_20s": clips_by_age["20s"],
            "clips_target": clips_by_age[target_age],
            "rate_controlled": include_vowel_rate,
            "vowel_tokens": len(d),
            "status": "insufficient matched support",
        }
    d["y"] = np.log(d.duration_ms.astype(float))
    d["age_target"] = (d.age == target_age).astype(float)
    if include_vowel_rate:
        d["vowel_rate"] = pd.to_numeric(d.vowel_rate, errors="coerce")
        rate_med = d.vowel_rate.median()
        d["vowel_rate"] = d.vowel_rate.fillna(rate_med)
        rate_sd = d.vowel_rate.std()
        d["vowel_rate"] = (d.vowel_rate - d.vowel_rate.mean()) / (rate_sd if rate_sd > 0 else 1.0)
    d["w"] = 1.0 / d.groupby(["speaker", "clip"])["phone"].transform("size").clip(lower=1)
    x = pd.DataFrame(index=d.index)
    x["age_target"] = d.age_target
    if include_vowel_rate:
        x["vowel_rate"] = d.vowel_rate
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
    xw = xw[:, keep]
    names = [name for name, use in zip(names, keep) if use]
    if "age_target" not in names:
        return {
            "language": lang,
            "contrast": f"{target_age} vs 20s",
            "shared_prompts": len(shared),
            "speakers_20s": speakers_by_age["20s"],
            "speakers_target": speakers_by_age[target_age],
            "clips_20s": clips_by_age["20s"],
            "clips_target": clips_by_age[target_age],
            "rate_controlled": include_vowel_rate,
            "vowel_tokens": len(d),
            "status": "age not estimable within prompts",
        }
    try:
        model = sm.OLS(yw, xw).fit(
            cov_type="cluster", cov_kwds={"groups": d.speaker.to_numpy(), "use_correction": True}
        )
        ix = names.index("age_target")
        beta, se = float(model.params[ix]), float(model.bse[ix])
        n_obs = len(d)
        k_params = len(names)
        prompt_df = len(shared)
        full_df_resid = n_obs - k_params - prompt_df
        absorbed_se_factor = (
            math.sqrt((n_obs - k_params) / full_df_resid) if full_df_resid > 0 else 1.0
        )
        se *= absorbed_se_factor
        clusters = d.speaker.nunique()
        crit = float(stats.t.ppf(0.975, max(int(clusters) - 1, 1)))
        p = float(2 * stats.t.sf(abs(beta / se), max(int(clusters) - 1, 1))) if se > 0 else np.nan
        low, high = beta - crit * se, beta + crit * se
        return {
            "language": lang,
            "contrast": f"{target_age} vs 20s",
            "shared_prompts": len(shared),
            "speakers_20s": speakers_by_age["20s"],
            "speakers_target": speakers_by_age[target_age],
            "clips_20s": clips_by_age["20s"],
            "clips_target": clips_by_age[target_age],
            "rate_controlled": include_vowel_rate,
            "vowel_tokens": len(d),
            "estimate_log": beta,
            "se_log": se,
            "change_pct": 100 * np.expm1(beta),
            "ci95_low_pct": 100 * np.expm1(low),
            "ci95_high_pct": 100 * np.expm1(high),
            "p_value": p,
            "status": "ok",
        }
    except Exception as exc:
        return {
            "language": lang,
            "contrast": f"{target_age} vs 20s",
            "shared_prompts": len(shared),
            "speakers_20s": speakers_by_age["20s"],
            "speakers_target": speakers_by_age[target_age],
            "clips_20s": clips_by_age["20s"],
            "clips_target": clips_by_age[target_age],
            "rate_controlled": include_vowel_rate,
            "vowel_tokens": len(d),
            "status": f"model error: {type(exc).__name__}",
        }


def random_effects_meta(rows: list[dict]):
    usable = [
        r
        for r in rows
        if r.get("status") == "ok"
        and np.isfinite(r.get("estimate_log", np.nan))
        and np.isfinite(r.get("se_log", np.nan))
    ]
    if len(usable) < 3:
        return None
    y = np.array([r["estimate_log"] for r in usable], dtype=float)
    v = np.array([r["se_log"] ** 2 for r in usable], dtype=float)
    w = 1.0 / v
    mu_fe = float(np.sum(w * y) / np.sum(w))
    q = float(np.sum(w * (y - mu_fe) ** 2))
    c = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    tau2 = max(0.0, (q - (len(y) - 1)) / c) if c > 0 else 0.0
    wr = 1.0 / (v + tau2)
    mu = float(np.sum(wr * y) / np.sum(wr))
    se = float(np.sqrt(1.0 / np.sum(wr)))
    lo, hi = mu - 1.96 * se, mu + 1.96 * se
    # small sample Hartung-Knapp sensitivity
    q_re = float(np.sum(wr * (y - mu) ** 2))
    hk_scale = max(1.0, q_re / (len(y) - 1))
    hk_se = float(se * np.sqrt(hk_scale))
    hk_crit = float(stats.t.ppf(0.975, len(y) - 1))
    hk_lo, hk_hi = mu - hk_crit * hk_se, mu + hk_crit * hk_se
    hk_p = float(2 * stats.t.sf(abs(mu / hk_se), len(y) - 1)) if hk_se > 0 else np.nan
    p = float(2 * stats.norm.sf(abs(mu / se))) if se > 0 else np.nan
    i2 = max(0.0, (q - (len(y) - 1)) / q) * 100 if q > 0 else 0.0
    return {
        "contrast": usable[0]["contrast"],
        "languages": len(y),
        "change_pct": 100 * np.expm1(mu),
        "ci95_low_pct": 100 * np.expm1(lo),
        "ci95_high_pct": 100 * np.expm1(hi),
        "p_value": p,
        "hk_change_pct": 100 * np.expm1(mu),
        "hk_ci95_low_pct": 100 * np.expm1(hk_lo),
        "hk_ci95_high_pct": 100 * np.expm1(hk_hi),
        "hk_p_value": hk_p,
        "hk_scale": hk_scale,
        "tau2_log": tau2,
        "cochran_q": q,
        "i2_pct": i2,
    }


def main(args):
    RESULTS.mkdir(mode=0o700, parents=True, exist_ok=True)
    langs = LANGS
    effects, effects_no_rate = [], []
    for lang in langs:
        tokens = load_tokens(lang, primary=True)
        for age in ["Teens", "30s", "40s", "50s"]:
            effects.append(fit_prompt_controlled(tokens, lang, age))
            effects_no_rate.append(
                fit_prompt_controlled(tokens, lang, age, include_vowel_rate=False)
            )

    valid_p = [
        r["p_value"]
        for r in effects
        if r.get("status") == "ok" and np.isfinite(r.get("p_value", np.nan))
    ]
    q_values = iter(multipletests(valid_p, method="fdr_bh")[1] if valid_p else [])
    for row in effects:
        row["fdr_q_value"] = (
            float(next(q_values))
            if row.get("status") == "ok" and np.isfinite(row["p_value"])
            else np.nan
        )
    meta = []
    rate_sensitivity = []
    for contrast in [f"{age} vs 20s" for age in ["Teens", "30s", "40s", "50s"]]:
        result = random_effects_meta([r for r in effects if r.get("contrast") == contrast])
        result_no_rate = random_effects_meta(
            [r for r in effects_no_rate if r.get("contrast") == contrast]
        )
        if result is not None:
            meta.append(result)
        for lang in langs:
            adjusted = next(
                (r for r in effects if r.get("language") == lang and r.get("contrast") == contrast),
                None,
            )
            unadjusted = next(
                (
                    r
                    for r in effects_no_rate
                    if r.get("language") == lang and r.get("contrast") == contrast
                ),
                None,
            )
            if (
                adjusted
                and unadjusted
                and adjusted.get("status") == "ok"
                and unadjusted.get("status") == "ok"
            ):
                rate_sensitivity.append(
                    {
                        "level": "language",
                        "language": lang,
                        "contrast": contrast,
                        "with_rate_change_pct": adjusted["change_pct"],
                        "with_rate_ci95_low_pct": adjusted["ci95_low_pct"],
                        "with_rate_ci95_high_pct": adjusted["ci95_high_pct"],
                        "with_rate_p": adjusted["p_value"],
                        "without_rate_change_pct": unadjusted["change_pct"],
                        "without_rate_ci95_low_pct": unadjusted["ci95_low_pct"],
                        "without_rate_ci95_high_pct": unadjusted["ci95_high_pct"],
                        "without_rate_p": unadjusted["p_value"],
                        "change_difference_pct": unadjusted["change_pct"] - adjusted["change_pct"],
                        "status": "sensitivity; no separate multiplicity correction",
                    }
                )
        if result is not None and result_no_rate is not None:
            rate_sensitivity.append(
                {
                    "level": "pooled_HK",
                    "language": "All estimable languages",
                    "contrast": contrast,
                    "with_rate_change_pct": result["hk_change_pct"],
                    "with_rate_ci95_low_pct": result["hk_ci95_low_pct"],
                    "with_rate_ci95_high_pct": result["hk_ci95_high_pct"],
                    "with_rate_p": result["hk_p_value"],
                    "without_rate_change_pct": result_no_rate["hk_change_pct"],
                    "without_rate_ci95_low_pct": result_no_rate["hk_ci95_low_pct"],
                    "without_rate_ci95_high_pct": result_no_rate["hk_ci95_high_pct"],
                    "without_rate_p": result_no_rate["hk_p_value"],
                    "change_difference_pct": result_no_rate["hk_change_pct"]
                    - result["hk_change_pct"],
                    "status": "modified Hartung–Knapp; no separate multiplicity correction",
                }
            )

    pd.DataFrame(effects).to_csv(RESULTS / "vowel_duration_effects_by_language.csv", index=False)
    pd.DataFrame(meta).to_csv(RESULTS / "cross_language_random_effects.csv", index=False)
    pd.DataFrame(rate_sensitivity).to_csv(
        RESULTS / "vowel_duration_rate_sensitivity.csv", index=False
    )
