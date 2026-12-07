import numpy as np
import pandas as pd

from .common import LANGS, load_tokens, log, write_csv
from .common import RESULTS as RESULTS_ROOT

RESULTS = RESULTS_ROOT / "interactions"


def sig_col(model, name):
    try:
        i = list(model.model.exog_names).index(name)
        beta, se = float(model.params.iloc[i]), float(model.bse.iloc[i])
        return beta, se, float(model.pvalues.iloc[i])
    except (ValueError, IndexError):
        return np.nan, np.nan, np.nan


def fit_absorbed(df, formula_terms, focus, age_filter=None):
    d = df.copy()
    if age_filter is not None:
        d = d[d.age.isin(age_filter)].copy()
    d = d[d.duration_ms.gt(0)].copy()
    if d.empty:
        raise ValueError("empty model data")
    d["y"] = np.log(d.duration_ms.astype(float).clip(lower=1))
    d["w"] = 1 / d.groupby(["speaker", "clip"])["y"].transform("size").clip(lower=1)
    x = pd.DataFrame(index=d.index)
    for nm, series in formula_terms.items():
        x[nm] = pd.to_numeric(series.loc[d.index], errors="coerce").astype(float)
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.fillna(x.median(numeric_only=True)).fillna(0)
    for col in ("phone_base", "gender"):
        if col in d:
            ds = pd.get_dummies(
                d[col].fillna("unknown").astype(str), prefix=col, drop_first=True, dtype=float
            )
            x = pd.concat([x, ds], axis=1)
    if "prompt" not in d:
        raise ValueError("missing prompt id")

    sw = np.sqrt(d.w.to_numpy(float))
    denom = d.groupby("prompt").w.transform("sum").to_numpy(float)
    ybar = d.assign(wy=d.w * d.y).groupby("prompt").wy.transform("sum").to_numpy(float) / denom
    xbar = (
        x.mul(d.w, axis=0).assign(_prompt=d.prompt.to_numpy()).groupby("_prompt").transform("sum")
    )
    for c in x.columns:
        xbar[c] = xbar[c].to_numpy() / denom
    yw = (d.y.to_numpy(float) - ybar) * sw
    xw = (x.to_numpy(float) - xbar.to_numpy(float)) * sw[:, None]
    keep = np.nanstd(xw, axis=0) > 1e-10
    names = list(x.columns)
    xw = xw[:, keep]
    names = [v for v, k in zip(names, keep) if k]
    if focus not in names:
        raise ValueError(f"focus {focus} is not estimable")
    import statsmodels.api as sm

    m = sm.OLS(yw, pd.DataFrame(xw, columns=names, index=d.index)).fit(
        cov_type="cluster", cov_kwds={"groups": d.speaker.to_numpy(), "use_correction": True}
    )
    return d, m


def run_position_interactions():
    out = []
    for lang in LANGS:
        d = load_tokens(lang)
        if d.empty:
            continue
        d = d[d.age.isin(["20s", "50s"])].copy()
        shared = set(d.groupby("prompt").age.nunique().loc[lambda x: x == 2].index)
        d = d[d.prompt.isin(shared)].copy()
        d["age50"] = (d.age == "50s").astype(float)
        d["phrase_final"] = d.phrase_final.astype(float)
        d["age_x_phrase_final"] = d.age50 * d.phrase_final
        d["vowel_rate"] = pd.to_numeric(d.vowel_rate, errors="coerce")
        d["vowel_rate"] = (d.vowel_rate - d.vowel_rate.mean()) / (d.vowel_rate.std() or 1)
        try:
            dd, m = fit_absorbed(
                d,
                {
                    "age50": d.age50,
                    "phrase_final": d.phrase_final,
                    "age_x_phrase_final": d.age_x_phrase_final,
                    "vowel_rate": d.vowel_rate,
                },
                "age_x_phrase_final",
                ["20s", "50s"],
            )
            beta, se, p = sig_col(m, "age_x_phrase_final")

            d2 = d[
                d.word_position.isin(
                    ["word_initial", "word_medial", "word_final", "single_vowel_word"]
                )
            ].copy()
            d2["age50"] = (d2.age == "50s").astype(float)
            d2["vowel_rate"] = (
                pd.to_numeric(d2.vowel_rate, errors="coerce")
                - pd.to_numeric(d2.vowel_rate, errors="coerce").mean()
            ) / (pd.to_numeric(d2.vowel_rate, errors="coerce").std() or 1)
            pos_terms = {"age50": d2.age50, "vowel_rate": d2.vowel_rate}
            cats = sorted(d2.word_position.unique())
            for cat in cats[1:]:
                d2[f"pos_{cat}"] = (d2.word_position == cat).astype(float)
                d2[f"age50_pos_{cat}"] = d2.age50 * d2[f"pos_{cat}"]
                pos_terms[f"pos_{cat}"] = d2[f"pos_{cat}"]
                pos_terms[f"age50_pos_{cat}"] = d2[f"age50_pos_{cat}"]
            _, m2 = fit_absorbed(d2, pos_terms, "age50", ["20s", "50s"])
            inter = [x for x in m2.model.exog_names if x.startswith("age50_pos_")]
            if inter:
                ix = [m2.model.exog_names.index(x) for x in inter]
                wald = m2.wald_test(np.eye(len(m2.params))[ix], scalar=True)
                wp = float(wald.pvalue)
            else:
                wp = np.nan
            out.append(
                {
                    "language": lang,
                    "tokens": len(dd),
                    "speakers": dd.speaker.nunique(),
                    "shared_prompts": len(shared),
                    "phrase_final_interaction_pct_extra": 100 * np.expm1(beta),
                    "ci95_low_pct_extra": 100 * np.expm1(beta - 1.96 * se),
                    "ci95_high_pct_extra": 100 * np.expm1(beta + 1.96 * se),
                    "phrase_interaction_p": p,
                    "word_position_interaction_omnibus_p": wp,
                    "mapped_tokens": len(d2),
                    "status": "ok",
                }
            )
        except Exception as e:
            out.append(
                {
                    "language": lang,
                    "tokens": len(d),
                    "speakers": d.speaker.nunique(),
                    "shared_prompts": len(shared),
                    "status": f"model_error:{type(e).__name__}:{str(e)[:80]}",
                }
            )
        log(f"POSITION_DONE language={lang} tokens={len(d)}")
    if out:
        from statsmodels.stats.multitest import multipletests

        for pcol, fcol in (
            ("phrase_interaction_p", "phrase_interaction_fdr_bh"),
            ("word_position_interaction_omnibus_p", "word_position_interaction_fdr_bh"),
        ):
            ix = [i for i, r in enumerate(out) if np.isfinite(r.get(pcol, np.nan))]
            if ix:
                padj = multipletests([out[i][pcol] for i in ix], method="fdr_bh")[1]
                for i, p in zip(ix, padj):
                    out[i][fcol] = float(p)
    write_csv(RESULTS / "age_by_position.csv", out)


def run_japanese_length():
    d = load_tokens("ja")
    d = d[d.age.isin(["20s", "50s"])].copy()
    shared = set(d.groupby("prompt").age.nunique().loc[lambda x: x == 2].index)
    d = d[d.prompt.isin(shared)].copy()
    d["age50"] = (d.age == "50s").astype(float)
    d["length_marked"] = d.length_marked.astype(float)
    d["age_x_length"] = d.age50 * d.length_marked
    d["vowel_rate"] = pd.to_numeric(d.vowel_rate, errors="coerce")
    d["vowel_rate"] = (d.vowel_rate - d.vowel_rate.mean()) / (d.vowel_rate.std() or 1)
    try:
        dd, m = fit_absorbed(
            d,
            {
                "age50": d.age50,
                "length_marked": d.length_marked,
                "age_x_length": d.age_x_length,
                "vowel_rate": d.vowel_rate,
            },
            "age_x_length",
            ["20s", "50s"],
        )
        beta, se, p = sig_col(m, "age_x_length")
        b0, se0, p0 = sig_col(m, "age50")
        row = {
            "language": "ja",
            "tokens": len(dd),
            "speakers": dd.speaker.nunique(),
            "shared_prompts": len(shared),
            "age_by_length_interaction_pct_extra": 100 * np.expm1(beta),
            "ci95_low_pct_extra": 100 * np.expm1(beta - 1.96 * se),
            "ci95_high_pct_extra": 100 * np.expm1(beta + 1.96 * se),
            "interaction_p": p,
            "age_effect_unmarked_pct": 100 * np.expm1(b0),
            "age_effect_unmarked_p": p0,
            "marked_tokens_20s": int(((dd.age == "20s") & (dd.length_marked == 1)).sum()),
            "marked_tokens_50s": int(((dd.age == "50s") & (dd.length_marked == 1)).sum()),
            "status": "operational MFA length labels; requires validation before phonological interpretation",
        }
    except Exception as e:
        row = {
            "language": "ja",
            "tokens": len(d),
            "speakers": d.speaker.nunique(),
            "shared_prompts": len(shared),
            "status": f"model_error:{type(e).__name__}:{str(e)[:100]}",
        }
    write_csv(RESULTS / "japanese_age_by_length.csv", [row])


def main(args):
    run_position_interactions()
    run_japanese_length()
