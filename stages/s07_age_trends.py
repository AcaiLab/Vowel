import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .common import (
    AGE_RANK,
    AGES,
    LANGS,
    load_tokens,
    log,
    normalize_binary_gender,
    write_csv,
)
from .common import RESULTS as RESULTS_ROOT

RESULTS = RESULTS_ROOT / "age_trends"


def fit_trend(data: pd.DataFrame) -> dict:
    d = data.copy()
    d = d[pd.to_numeric(d.duration_ms, errors="coerce").gt(0)].copy()
    d["y"] = np.log(pd.to_numeric(d.duration_ms, errors="coerce").clip(lower=1))
    d["age_rank"] = d.age.map(AGE_RANK).astype(float)
    d["age_rank_sq"] = (d.age_rank - 2) ** 2
    d["vowel_rate"] = pd.to_numeric(d.vowel_rate, errors="coerce")
    d["vowel_rate"] = (d.vowel_rate - d.vowel_rate.mean()) / (d.vowel_rate.std() or 1)
    d["w"] = 1.0 / d.groupby("speaker").speaker.transform("size").astype(float)
    x = pd.DataFrame(
        {
            "age_rank": d.age_rank,
            "age_rank_sq": d.age_rank_sq,
            "vowel_rate": d.vowel_rate,
        },
        index=d.index,
    )
    for col in ("phone_base", "gender"):
        x = pd.concat(
            [
                x,
                pd.get_dummies(
                    d[col].fillna("unknown").astype(str), prefix=col, drop_first=True, dtype=float
                ),
            ],
            axis=1,
        )
    den = d.groupby("prompt").w.transform("sum").to_numpy(float)
    ybar = (d.y * d.w).groupby(d.prompt).transform("sum").to_numpy(float) / den
    xbar = x.mul(d.w, axis=0).groupby(d.prompt).transform("sum").div(den, axis=0)
    sw = np.sqrt(d.w.to_numpy(float))
    yw = (d.y.to_numpy(float) - ybar) * sw
    xw = (x.to_numpy(float) - xbar.to_numpy(float)) * sw[:, None]
    keep = np.nanstd(xw, axis=0) > 1e-10
    names = list(x.columns)
    xw = xw[:, keep]
    names = [name for name, ok in zip(names, keep) if ok]
    if "age_rank" not in names:
        raise ValueError("age rank not estimable after prompt absorption")
    import statsmodels.api as sm

    model = sm.OLS(yw, pd.DataFrame(xw, columns=names)).fit(
        cov_type="cluster", cov_kwds={"groups": d.speaker.to_numpy(), "use_correction": True}
    )
    result = {"tokens": len(d), "speakers": d.speaker.nunique(), "prompts": d.prompt.nunique()}
    for name in ("age_rank", "age_rank_sq"):
        if name in model.params.index:
            i = model.params.index.get_loc(name)
            result[f"{name}_beta"] = float(model.params.iloc[i])
            result[f"{name}_se"] = float(model.bse.iloc[i])
            result[f"{name}_p"] = float(model.pvalues.iloc[i])
        else:
            result[f"{name}_beta"] = np.nan
            result[f"{name}_se"] = np.nan
            result[f"{name}_p"] = np.nan
    return result


def run_age_trend_robustness(draws: int = 50, max_per_age_gender: int = 60) -> None:
    full_rows = []
    draw_rows = []
    for lang in LANGS:
        d = load_tokens(lang)
        d = d[d.age.isin(AGES)].copy()
        d["gender_binary"] = d.gender.map(normalize_binary_gender)
        prompt_support = d.groupby("prompt").age.nunique()
        supported = set(prompt_support[prompt_support >= 3].index)
        minimum_prompt_age_bins = 3
        if len(supported) < 10:
            supported = set(prompt_support[prompt_support >= 2].index)
            minimum_prompt_age_bins = 2
        d = d[d.prompt.isin(supported)].copy()
        if d.empty:
            full_rows.append({"language": lang, "status": "no prompt-overlap data"})
            continue
        try:
            fit = fit_trend(d)
            full_rows.append(
                {
                    "language": lang,
                    "analysis": "equal-speaker-weighted_prompt_overlap",
                    "minimum_prompt_age_bins": minimum_prompt_age_bins,
                    **fit,
                    "linear_pct_per_adjacent_age_bin_at_center": 100
                    * np.expm1(fit["age_rank_beta"]),
                    "linear_ci95_low_pct": 100
                    * np.expm1(fit["age_rank_beta"] - 1.96 * fit["age_rank_se"]),
                    "linear_ci95_high_pct": 100
                    * np.expm1(fit["age_rank_beta"] + 1.96 * fit["age_rank_se"]),
                }
            )
        except Exception as exc:
            full_rows.append(
                {
                    "language": lang,
                    "analysis": "equal-speaker-weighted_prompt_overlap",
                    "status": f"fit_error:{type(exc).__name__}:{str(exc)[:100]}",
                }
            )
            log(f"TREND_FULL_FAIL language={lang} {type(exc).__name__}:{str(exc)[:120]}")
            continue

        speaker_meta = (
            d.groupby("speaker")
            .agg(
                age=("age", lambda x: x.mode().iloc[0]),
                gender=(
                    "gender_binary",
                    lambda x: x.mode().iloc[0] if not x.mode().empty else None,
                ),
            )
            .reset_index()
        )
        cells = {
            (age, gender): speaker_meta[
                (speaker_meta.age == age) & (speaker_meta.gender == gender)
            ].speaker.tolist()
            for age in AGES
            for gender in ("female", "male")
        }
        n_cell = min(len(v) for v in cells.values())
        n_take = min(max_per_age_gender, n_cell)
        log(
            f"TREND_BALANCED_START language={lang} speaker_balanced_n_per_age_gender={n_take} draws={draws} prompt_support={len(supported)}"
        )
        if n_take < 10:
            log(f"TREND_BALANCED_SKIP language={lang} minimum_cell={n_take}")
            continue
        rng = np.random.default_rng(20261204 + LANGS.index(lang))
        for draw in range(1, draws + 1):
            chosen = []
            for age in AGES:
                for gender in ("female", "male"):
                    pool = cells[(age, gender)]
                    chosen.extend(rng.choice(pool, size=n_take, replace=False).tolist())
            sub = d[d.speaker.isin(chosen)].copy()
            try:
                result = fit_trend(sub)
                draw_rows.append(
                    {
                        "language": lang,
                        "draw": draw,
                        "speakers": result["speakers"],
                        "tokens": result["tokens"],
                        "prompts": result["prompts"],
                        "linear_beta": result["age_rank_beta"],
                        "linear_p": result["age_rank_p"],
                        "quadratic_beta": result["age_rank_sq_beta"],
                        "quadratic_p": result["age_rank_sq_p"],
                    }
                )
            except Exception as exc:
                draw_rows.append(
                    {"language": lang, "draw": draw, "status": f"fit_error:{type(exc).__name__}"}
                )
            if draw % 10 == 0 or draw == draws:
                log(f"TREND_BALANCED_PROGRESS language={lang} draw={draw}/{draws}")

    for pcol, qcol in (("age_rank_p", "linear_fdr_bh"), ("age_rank_sq_p", "quadratic_fdr_bh")):
        ix = [i for i, r in enumerate(full_rows) if np.isfinite(r.get(pcol, np.nan))]
        if ix:
            qvals = multipletests([full_rows[i][pcol] for i in ix], method="fdr_bh")[1]
            for i, q in zip(ix, qvals):
                full_rows[i][qcol] = float(q)
    summary = []
    draw_frame = pd.DataFrame(draw_rows)
    if not draw_frame.empty:
        for lang, g in draw_frame.groupby("language"):
            g = g.dropna(subset=["linear_beta", "quadratic_beta"])
            if g.empty:
                continue
            summary.append(
                {
                    "language": lang,
                    "successful_balanced_draws": len(g),
                    "speakers_per_age_gender_cell": int(g.speakers.min() // 10),
                    "linear_beta_median": float(g.linear_beta.median()),
                    "linear_beta_draw_ci95_low": float(g.linear_beta.quantile(0.025)),
                    "linear_beta_draw_ci95_high": float(g.linear_beta.quantile(0.975)),
                    "linear_pct_per_age_bin_median": float(100 * np.expm1(g.linear_beta.median())),
                    "fraction_linear_positive": float((g.linear_beta > 0).mean()),
                    "fraction_linear_p_lt_05": float((g.linear_p < 0.05).mean()),
                    "quadratic_beta_median": float(g.quadratic_beta.median()),
                    "fraction_quadratic_negative": float((g.quadratic_beta < 0).mean()),
                    "fraction_quadratic_p_lt_05": float((g.quadratic_p < 0.05).mean()),
                    "quadratic_p_median": float(g.quadratic_p.median()),
                }
            )
    write_csv(RESULTS / "age_trend_equal_speaker_full.csv", full_rows)
    write_csv(RESULTS / "age_trend_balanced_draws.csv", draw_rows)
    write_csv(RESULTS / "age_trend_balanced_summary.csv", summary)
    log(
        f"TREND_END full_languages={len(full_rows)} balanced_languages={len(summary)} outputs={RESULTS}"
    )


def main(args):
    run_age_trend_robustness()
