"""Second targeting round: cross-fitted policies valued with a doubly robust estimator.

The plan (policies, model, folds, win criteria) was committed in DECISIONS.md, section 24, before this was run.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from src.data import REPORTS, config, load
from src.decision import PER, top_share
from src.effects import holm
from src.uplift import OUTCOMES, arm_predictions

ARMS = ["control", "mens", "womens"]  # column order of every three-column array below
CONTROL, MENS, WOMENS = range(3)
BENCHMARK, MODEL, RULE = "Mens to everyone", "Best e-mail per customer (model)", "Simple rule (past purchases)"
CURVE_COSTS = np.round(np.arange(0.01, 0.501, 0.01), 2)


def cross_fit(df: pd.DataFrame, folds: int, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Out-of-fold predictions (customers x arms) per outcome, and each customer's fold."""
    predictions = {outcome: np.full((len(df), len(ARMS)), np.nan) for outcome in OUTCOMES}
    fold = np.empty(len(df), dtype=int)
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for k, (train, test) in enumerate(splitter.split(df, df["arm"])):
        fold[test] = k
        for outcome in OUTCOMES:
            predicted = arm_predictions(df.iloc[train], df.iloc[test], outcome, seed)
            predictions[outcome][test] = np.column_stack([predicted[a] for a in ARMS])
    return predictions, fold


def aipw_scores(y, arm, predicted, probability: float = 1 / 3) -> np.ndarray:
    """Per-customer estimate of the outcome under each arm (doubly robust).

    Start from the model's prediction. For the arm the customer really got, add the prediction error divided by the
    assignment probability. The probability is known here, so averages are unbiased even if the model is poor.
    """
    received = np.asarray(arm)[:, None] == np.array(ARMS)
    return predicted + received / probability * (np.asarray(y, float)[:, None] - predicted)


def value(scores, policy, baseline, margin: float, cost: float, alpha: float = 0.05) -> dict:
    """Profit per 1,000 customers of `policy` minus `baseline`; both hold an arm index per customer (or one for all)."""
    rows = np.arange(len(scores))
    policy, baseline = np.broadcast_to(policy, len(rows)), np.broadcast_to(baseline, len(rows))
    extra_mail = (policy != CONTROL).astype(float) - (baseline != CONTROL)
    gain = PER * (margin * (scores[rows, policy] - scores[rows, baseline]) - cost * extra_mail)
    mean, se = gain.mean(), gain.std(ddof=1) / np.sqrt(len(gain))
    half = stats.norm.ppf(1 - alpha / 2) * se
    return {"profit": mean, "se": se, "ci_low": mean - half, "ci_high": mean + half,
            "p_value": 2 * stats.norm.sf(abs(mean / se)) if se > 0 else 1.0}


def build_policies(df: pd.DataFrame, predictions: dict, fold) -> dict[str, np.ndarray | int]:
    spend = predictions["spend"]
    out = {
        BENCHMARK: MENS,
        "Womens to everyone": WOMENS,
        MODEL: np.where(spend[:, WOMENS] > spend[:, MENS], WOMENS, MENS),
        RULE: np.where(df["seg_bought"] == "womens only", WOMENS, MENS),
    }
    for outcome in OUTCOMES:  # top half within each fold, because each fold has its own model
        uplift = predictions[outcome][:, MENS] - predictions[outcome][:, CONTROL]
        chosen = np.zeros(len(df), dtype=bool)
        for k in np.unique(fold):
            chosen[fold == k] = top_share(uplift[fold == k], 0.5)
        out[f"Mens to top half ({outcome} model)"] = np.where(chosen, MENS, CONTROL)
    return out


def compare(scores, policies: dict, margin: float, cost: float, alpha: float = 0.05) -> pd.DataFrame:
    """Every policy against no e-mail and against the benchmark, with the win rule fixed in the plan."""
    rows = []
    for name, policy in policies.items():
        row = {"policy": name, "emailed_share": np.mean(np.broadcast_to(policy, len(scores)) != CONTROL),
               "womens_share": np.mean(np.broadcast_to(policy, len(scores)) == WOMENS)}
        for label, baseline in [("vs_none", CONTROL), ("vs_mens_all", policies[BENCHMARK])]:
            row |= {f"{label}_{k}": v for k, v in value(scores, policy, baseline, margin, cost, alpha).items()}
        rows.append(row)
    table = pd.DataFrame(rows)
    challenger = table["policy"].isin([MODEL, RULE])
    table.loc[challenger, "holm_p"] = holm(table.loc[challenger, "vs_mens_all_p_value"])
    table["win"] = challenger & (table["vs_mens_all_ci_low"] > 0) & (table["holm_p"] < alpha)
    return table


def cost_curve(scores, policies: dict, margin: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Profit by cost per e-mail, and the costs at which two policies earn the same.

    Profit falls in a straight line with cost, so a crossover is (difference at zero cost) / (difference in mail sent).
    """
    lines = {k: v for k, v in policies.items() if k == BENCHMARK or "top half" in k}
    curve = pd.DataFrame([{"policy": name, "cost_per_email": c, **value(scores, policy, CONTROL, margin, c)}
                          for name, policy in lines.items() for c in CURVE_COSTS])
    pairs = [(name, "No e-mail", CONTROL) for name in lines]
    pairs += [(BENCHMARK, name, policy) for name, policy in lines.items() if name != BENCHMARK]
    crossings = []
    for name, other, baseline in pairs:
        free = value(scores, lines[name], baseline, margin, 0.0)
        mail = np.mean(np.broadcast_to(lines[name], len(scores)) != CONTROL) - np.mean(
            np.broadcast_to(baseline, len(scores)) != CONTROL)
        crossings.append({"policy": name, "other": other,
                          **{k: free[v] / PER / mail for k, v in
                             [("crossover_cost", "profit"), ("ci_low", "ci_low"), ("ci_high", "ci_high")]}})
    return curve, pd.DataFrame(crossings)


def run(df: pd.DataFrame, folds: int, seed: int, margin: float, cost: float) -> tuple[pd.DataFrame, np.ndarray, dict]:
    predictions, fold = cross_fit(df, folds, seed)
    scores = aipw_scores(df["spend"], df["arm"], predictions["spend"])
    policies = build_policies(df, predictions, fold)
    return compare(scores, policies, margin, cost), scores, policies


def main() -> None:
    cfg, costs, df = config(), config("costs"), load()
    margin, cost, folds = costs["gross_margin"], costs["cost_per_email"], cfg["targeting"]["folds"]
    table, scores, policies = run(df, folds, cfg["seed"], margin, cost)
    head_to_head = pd.DataFrame([{"policy": MODEL, "baseline": RULE,
                                  **value(scores, policies[MODEL], policies[RULE], margin, cost)}])
    curve, crossings = cost_curve(scores, policies, margin)

    seeds = [cfg["seed"] + i for i in range(1, cfg["targeting"]["stability_seeds"] + 1)]
    others = Parallel(n_jobs=min(4, cpu_count()))(delayed(run)(df, folds, s, margin, cost) for s in seeds)
    others = pd.concat([t.assign(seed=s) for s, (t, _, _) in zip(seeds, others, strict=True)])
    stability = others.groupby("policy", sort=False)["vs_mens_all_profit"].agg(["min", "median", "max"]).reset_index()

    outputs = {"targeting": table, "targeting_model_vs_rule": head_to_head, "targeting_stability": stability,
               "cost_curve": curve, "cost_crossovers": crossings}
    for name, out in outputs.items():
        out.to_csv(REPORTS / f"{name}.csv", index=False)
        if name != "cost_curve":
            print(f"\n{name}\n{out.round(4).T.to_string()}")


if __name__ == "__main__":
    main()
