"""Average effects: Welch intervals, bootstrap check, CUPED, regression adjustment, multiple comparisons."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.data import COVARIATES, REPORTS, TREATMENTS, config, load
from src.design import mde_from_se, power_at


def welch(treated, control, alpha: float = 0.05) -> dict:
    """Difference in means with unequal variances. For 0/1 metrics this is the two-proportion z-test."""
    t, c = np.asarray(treated, float), np.asarray(control, float)
    vt, vc = t.var(ddof=1) / len(t), c.var(ddof=1) / len(c)
    diff, se = t.mean() - c.mean(), np.sqrt(vt + vc)
    dof = (vt + vc) ** 2 / (vt**2 / (len(t) - 1) + vc**2 / (len(c) - 1))
    half = stats.t.ppf(1 - alpha / 2, dof) * se
    return {"diff": diff, "se": se, "ci_low": diff - half, "ci_high": diff + half,
            "p_value": 2 * stats.t.sf(abs(diff / se), dof)}


def relative_lift(treated, control, alpha: float = 0.05) -> dict:
    """Lift = treated mean / control mean - 1. Delta-method interval on the log ratio."""
    t, c = np.asarray(treated, float), np.asarray(control, float)
    log_ratio = np.log(t.mean() / c.mean())
    se = np.sqrt(t.var(ddof=1) / len(t) / t.mean() ** 2 + c.var(ddof=1) / len(c) / c.mean() ** 2)
    z = stats.norm.ppf(1 - alpha / 2)
    return {"lift": np.expm1(log_ratio), "lift_low": np.expm1(log_ratio - z * se),
            "lift_high": np.expm1(log_ratio + z * se)}


def bootstrap_means(x, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Means of `reps` ordinary bootstrap resamples.

    Spend has few distinct values (99% are zero), so drawing how often each distinct value appears from a
    multinomial gives exactly the usual resampling distribution, much faster than resampling rows.
    """
    values, counts = np.unique(np.asarray(x, float), return_counts=True)
    n = counts.sum()
    return rng.multinomial(n, counts / n, size=reps) @ values / n


def bootstrap_ci(treated, control, reps: int, rng: np.random.Generator, alpha: float = 0.05) -> dict:
    """Percentile intervals for the difference in means and the relative lift."""
    t, c = bootstrap_means(treated, reps, rng), bootstrap_means(control, reps, rng)
    q = [alpha / 2, 1 - alpha / 2]
    (low, high), (lift_low, lift_high) = np.quantile(t - c, q), np.quantile(t / c - 1, q)
    return {"boot_low": low, "boot_high": high, "boot_lift_low": lift_low, "boot_lift_high": lift_high}


def main_effects(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    # mens vs womens is the "which e-mail" question; it is reported but kept out of the six-test family
    for a, b in [("mens", "control"), ("womens", "control"), ("mens", "womens")]:
        for metric in cfg["metrics"]:
            t, c = df.loc[df["arm"] == a, metric], df.loc[df["arm"] == b, metric]
            result = welch(t, c, cfg["alpha"])
            rows.append({"treatment": a, "baseline": b, "metric": metric,
                         "treated_mean": t.mean(), "baseline_mean": c.mean(),
                         **result, "mde_actual_se": mde_from_se(result["se"], cfg["alpha"], cfg["power"]),
                         # What-if for a same-size repeat, not evidence about this test
                         "repeat_power_at_estimate": power_at(result["diff"], result["se"], cfg["alpha"]),
                         "repeat_power_at_ci_low": power_at(result["ci_low"], result["se"], cfg["alpha"]),
                         **relative_lift(t, c, cfg["alpha"]),
                         **bootstrap_ci(t, c, cfg["bootstrap_reps"], rng, cfg["alpha"])})
    return pd.DataFrame(rows)


def spend_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Spend per customer = conversion rate x spend per buyer. Descriptive: buyers are chosen after treatment."""
    buyers = df[df["spend"] > 0].groupby("arm")["spend"]
    return pd.DataFrame({"conversion_rate": df.groupby("arm")["conversion"].mean(), "buyers": buyers.size(),
                         "spend_per_buyer": buyers.mean(), "median_spend_per_buyer": buyers.median(),
                         "spend_per_customer": df.groupby("arm")["spend"].mean()})


def spend_caps(df: pd.DataFrame, caps=(100, 200, 300)) -> pd.DataFrame:
    """Robustness: does the spend effect depend on a few very large orders? Cap each customer's spend and redo."""
    return pd.DataFrame([{"cap": cap, "treatment": arm,
                          **welch(df.loc[df["arm"] == arm, "spend"].clip(upper=cap),
                                  df.loc[df["arm"] == "control", "spend"].clip(upper=cap))}
                         for cap in caps for arm in TREATMENTS])


# --- variance reduction -----------------------------------------------------------------------------

def cuped(y, x) -> np.ndarray:
    """Y - theta * (X - mean X), with theta = cov(Y, X) / var(X) pooled over arms. X must be pre-period."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = np.cov(y, x)[0, 1] / x.var(ddof=1)
    return y - theta * (x - x.mean())


def regression_adjusted(y, treated, covariates: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Lin (2013): centred covariates fully interacted with treatment, HC2 robust standard errors."""
    x = covariates.to_numpy(float)
    x = x - x.mean(axis=0)
    t = np.asarray(treated, float)
    design = np.column_stack([np.ones(len(t)), t, x, x * t[:, None]])
    fit = sm.OLS(np.asarray(y, float), design).fit(cov_type="HC2")
    low, high = fit.conf_int(alpha)[1]
    return {"diff": fit.params[1], "se": fit.bse[1], "ci_low": low, "ci_high": high, "p_value": fit.pvalues[1]}


def variance_reduction(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    x = pd.get_dummies(df[COVARIATES], drop_first=True, dtype=float)
    rows = []
    for arm in TREATMENTS:
        pair = df[df["arm"].isin([arm, "control"])]
        treated = (pair["arm"] == arm).to_numpy()
        for metric in cfg["metrics"]:
            y = pair[metric].to_numpy(float)
            adjusted = cuped(y, pair["history"])
            results = {
                "unadjusted": welch(y[treated], y[~treated], cfg["alpha"]),
                "CUPED (history)": welch(adjusted[treated], adjusted[~treated], cfg["alpha"]),
                "regression (all covariates)": regression_adjusted(y, treated, x.loc[pair.index], cfg["alpha"]),
            }
            base = results["unadjusted"]["se"]
            corr = np.corrcoef(y, pair["history"])[0, 1]
            for method, r in results.items():
                rows.append({"treatment": arm, "metric": metric, "method": method, **r,
                             "ci_width": r["ci_high"] - r["ci_low"], "variance_reduction": 1 - (r["se"] / base) ** 2,
                             "corr_with_history": corr})
    return pd.DataFrame(rows)


# --- multiple comparisons ---------------------------------------------------------------------------

def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values: controls the chance of ANY false positive."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1)
    return out


def benjamini_hochberg(p) -> np.ndarray:
    """BH step-up adjusted p-values: controls the expected SHARE of discoveries that are false."""
    p = np.asarray(p, float)
    order = np.argsort(p)[::-1]
    stepped = np.minimum.accumulate(p[order] * len(p) / np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1)
    return out


def corrections(effects: pd.DataFrame, alpha: float) -> pd.DataFrame:
    family = effects.loc[effects["baseline"] == "control", ["treatment", "metric", "p_value"]].copy()
    family["bonferroni"] = np.minimum(family["p_value"] * len(family), 1)
    family["holm"] = holm(family["p_value"])
    family["bh"] = benjamini_hochberg(family["p_value"])
    family["survives_holm"] = family["holm"] < alpha
    return family


def main() -> None:
    cfg, df = config(), load()
    effects = main_effects(df, cfg)
    outputs = {"effects": effects, "spend_breakdown": spend_breakdown(df).reset_index(),
               "spend_caps": spend_caps(df),
               "variance_reduction": variance_reduction(df, cfg), "corrections": corrections(effects, cfg["alpha"])}
    for name, table in outputs.items():
        table.to_csv(REPORTS / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(5).to_string(index=False)}")


if __name__ == "__main__":
    main()
