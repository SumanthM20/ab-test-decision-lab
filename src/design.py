"""Was the experiment set up properly, and what could it detect?"""

import numpy as np
import pandas as pd
from scipy import stats

from src.data import COVARIATES, REPORTS, TREATMENTS, config, load


def srm_test(counts, expected_share=None) -> tuple[float, float]:
    """Sample ratio mismatch: chi-square test of arm counts against the planned split."""
    counts = np.asarray(counts, dtype=float)
    share = np.full(len(counts), 1 / len(counts)) if expected_share is None else np.asarray(expected_share)
    result = stats.chisquare(counts, counts.sum() * share)
    return float(result.statistic), float(result.pvalue)


def smd(treated, control) -> float:
    """Standardized mean difference: gap in means divided by the pooled standard deviation."""
    pooled = np.sqrt((np.var(treated, ddof=1) + np.var(control, ddof=1)) / 2)
    return float((np.mean(treated) - np.mean(control)) / pooled)


def balance_table(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.get_dummies(df[COVARIATES], dtype=float)
    control = df["arm"] == "control"
    table = pd.DataFrame({"control_mean": x[control].mean()})
    for arm in TREATMENTS:
        treated = df["arm"] == arm
        table[f"{arm}_mean"] = x[treated].mean()
        table[f"{arm}_smd"] = [smd(x.loc[treated, c], x.loc[control, c]) for c in x]
    return table.rename_axis("covariate")


def z_sum(alpha: float, power: float) -> float:
    return stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)


def mde(sd: float, n_per_arm: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest true difference in means detected with the given power (two-sided, equal arms)."""
    return z_sum(alpha, power) * sd * np.sqrt(2 / n_per_arm)


def mde_from_se(se: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Same quantity from a standard error, so each arm keeps its own variance and size."""
    return z_sum(alpha, power) * se


def power_at(effect: float, se: float, alpha: float = 0.05) -> float:
    """Chance that a two-sided test with this standard error is significant if `effect` is the true effect."""
    z = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.sf(z - effect / se) + stats.norm.cdf(-z - effect / se))


def sample_size(sd: float, effect: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Customers needed per arm to detect `effect`. Inverse of mde()."""
    return int(np.ceil(2 * (z_sum(alpha, power) * sd / effect) ** 2))


def power_table(df: pd.DataFrame, cfg: dict, breakeven_spend: float) -> pd.DataFrame:
    """Planning figures: both arms are assumed to have the control arm's SD, as they would be before a test.

    effects.csv holds the MDE from the actual standard errors, which is larger where treatment raised the variance.
    """
    control = df[df["arm"] == "control"]
    n = df["arm"].value_counts().min()
    strict = cfg["alpha"] / (len(cfg["metrics"]) * len(TREATMENTS))
    targets = [(m, cfg["target_effects"][m], "smaller target") for m in cfg["metrics"]]
    targets.append(("spend", breakeven_spend, "break-even on e-mail cost"))
    rows = []
    for metric, target, label in targets:
        mean, sd = control[metric].mean(), control[metric].std()
        rows.append({
            "metric": metric,
            "control_mean": mean,
            "control_sd": sd,
            "n_per_arm": n,
            "planning_mde": mde(sd, n, cfg["alpha"], cfg["power"]),
            "planning_mde_relative": mde(sd, n, cfg["alpha"], cfg["power"]) / mean,
            "planning_mde_strictest_holm_step": mde(sd, n, strict, cfg["power"]),
            "target": label,
            "target_effect": target,
            "n_per_arm_for_target": sample_size(sd, target, cfg["alpha"], cfg["power"]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    cfg, costs, df = config(), config("costs"), load()
    counts = df["arm"].value_counts()
    chi2, p = srm_test(counts)
    pd.DataFrame([{**counts.to_dict(), "chi2": chi2, "p_value": p, "passed": p > cfg["srm_alpha"]}]).to_csv(
        REPORTS / "srm.csv", index=False)
    print(f"SRM: {counts.to_dict()}  chi2={chi2:.3f}  p={p:.3f}")

    balance = balance_table(df)
    balance.to_csv(REPORTS / "balance.csv")
    worst = balance[[f"{a}_smd" for a in TREATMENTS]].abs().max().max()
    print(f"Balance: largest |SMD| = {worst:.4f} (threshold {cfg['smd_threshold']})")

    table = power_table(df, cfg, costs["cost_per_email"] / costs["gross_margin"])
    table.to_csv(REPORTS / "power.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
