"""Turn effects into dollars: incremental profit per 1,000 customers for each e-mail policy."""

import numpy as np
import pandas as pd
from scipy import stats

from src.data import REPORTS, TREATMENTS, config, load
from src.uplift import SCORE_NAMES, SCORES

PER = 1000


def profit_contrast(arm, spend, policy, baseline, margin: float, cost: float, alpha: float = 0.05) -> dict:
    """Profit per 1,000 customers of `policy` minus `baseline`. Each gives every customer an arm to receive.

    Customers for whom the two policies agree contribute exactly zero. Where they differ, the randomized arms give
    an unbiased estimate: compare customers who happened to receive what the policy wants with those who happened
    to receive what the baseline wants.
    """
    arm, policy, baseline = (np.asarray(v, dtype=object) for v in (arm, policy, baseline))
    policy, baseline = np.broadcast_to(policy, arm.shape), np.broadcast_to(baseline, arm.shape)
    spend = np.asarray(spend, float)
    value = variance = 0.0
    for a in np.unique(policy.astype(str)):
        for b in np.unique(baseline.astype(str)):
            cell = (policy == a) & (baseline == b)
            if a == b or not cell.any():
                continue
            t, c = spend[cell & (arm == a)], spend[cell & (arm == b)]
            share, extra_cost = cell.mean(), cost * (int(a != "control") - int(b != "control"))
            value += share * (margin * (t.mean() - c.mean()) - extra_cost)
            variance += (share * margin) ** 2 * (t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    se = np.sqrt(variance)
    half = stats.norm.ppf(1 - alpha / 2) * se
    return {"profit": PER * value, "ci_low": PER * (value - half), "ci_high": PER * (value + half), "se": PER * se}


def top_share(score, fraction: float) -> np.ndarray:
    """True for the `fraction` of customers with the highest score."""
    chosen = np.zeros(len(score), dtype=bool)
    chosen[np.argsort(-np.asarray(score), kind="stable")[: round(fraction * len(score))]] = True
    return chosen


def policies(scores: np.ndarray, fraction: float) -> dict[str, np.ndarray | str]:
    """Policies compared on held-out customers. The spend model is primary because profit depends on spend."""
    s = pd.DataFrame(scores, columns=SCORE_NAMES)
    pct = f"{fraction:.0%}"
    return {
        "Mens e-mail to everyone": "mens",
        "Womens e-mail to everyone": "womens",
        f"Mens to top {pct} (spend model)": np.where(top_share(s["mens_spend"], fraction), "mens", "control"),
        f"Mens to top {pct} (visit model)": np.where(top_share(s["mens_visit"], fraction), "mens", "control"),
        "Best e-mail per customer (spend model)": np.where(s["womens_spend"] > s["mens_spend"], "womens", "mens"),
        "Best e-mail per customer (visit model)": np.where(s["womens_visit"] > s["mens_visit"], "womens", "mens"),
    }


def compare_policies(df: pd.DataFrame, rows, scores, fraction: float, margin: float, cost: float) -> pd.DataFrame:
    """Main split gives the estimate and interval; the other splits show how much a lucky split matters."""
    table = []
    for r in range(len(rows)):
        test = df.iloc[rows[r]]
        for name, policy in policies(scores[r], fraction).items():
            row = {"split": r, "policy": name, "emailed_share": np.mean(np.asarray(policy) != "control")}
            for label, baseline in [("vs_none", "control"), ("vs_mens_all", "mens")]:
                result = profit_contrast(test["arm"], test["spend"], policy, baseline, margin, cost)
                row |= {f"{label}_{k}": v for k, v in result.items() if k != "se"}
            table.append(row)
    table = pd.DataFrame(table)
    main_split = table[table["split"] == 0].drop(columns="split").set_index("policy")
    repeats = table[table["split"] > 0].groupby("policy")
    main_split["repeat_median_vs_none"] = repeats["vs_none_profit"].median()
    main_split["repeat_median_vs_mens_all"] = repeats["vs_mens_all_profit"].median()
    main_split["repeats_beating_mens_all"] = repeats["vs_mens_all_profit"].apply(lambda x: (x > 0).mean())
    return main_split.reset_index()


def sensitivity(df: pd.DataFrame, test: pd.DataFrame, targeted, costs: dict) -> pd.DataFrame:
    """Full-sample profit of each e-mail, and held-out targeting minus everyone, over the assumption grid."""
    rows = []
    for margin in costs["sensitivity"]["gross_margin"]:
        for cost in costs["sensitivity"]["cost_per_email"]:
            row = {"gross_margin": margin, "cost_per_email": cost}
            for arm in TREATMENTS:
                r = profit_contrast(df["arm"], df["spend"], arm, "control", margin, cost)
                row |= {f"{arm}_profit": r["profit"], f"{arm}_low": r["ci_low"], f"{arm}_high": r["ci_high"]}
            r = profit_contrast(test["arm"], test["spend"], targeted, "mens", margin, cost)
            row |= {"targeting_gain": r["profit"], "targeting_gain_low": r["ci_low"],
                    "targeting_gain_high": r["ci_high"]}
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    cfg, costs, df = config(), config("costs"), load()
    margin, cost, fraction = costs["gross_margin"], costs["cost_per_email"], cfg["uplift"]["target_fraction"]
    saved = np.load(SCORES)
    rows, scores = saved["rows"], saved["scores"]

    full = [{"policy": f"{a.title()} e-mail to everyone", "baseline": b,
             **profit_contrast(df["arm"], df["spend"], a, b, margin, cost)}
            for a, b in [("mens", "control"), ("womens", "control"), ("mens", "womens")]]
    full = pd.DataFrame(full)
    # Cost at which profit, and the lower end of its interval, reach zero
    full["break_even_cost"] = np.where(full["baseline"] == "control", full["profit"] / PER + cost, np.nan)
    full["break_even_cost_low"] = np.where(full["baseline"] == "control", full["ci_low"] / PER + cost, np.nan)

    targeted = np.where(top_share(scores[0][:, SCORE_NAMES.index("mens_spend")], fraction), "mens", "control")
    outputs = {"decision_full": full,
               "decision_policies": compare_policies(df, rows, scores, fraction, margin, cost),
               "sensitivity": sensitivity(df, df.iloc[rows[0]], targeted, costs)}
    for name, table in outputs.items():
        table.to_csv(REPORTS / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
