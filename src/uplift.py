"""Who responds more? Pre-specified segment tests, then a T-learner judged on held-out customers."""

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from src.data import COVARIATES, REPORTS, ROOT, TREATMENTS, config, load
from src.effects import benjamini_hochberg, holm, welch

SCORES = ROOT / "data" / "interim" / "scores.npz"
SEGMENTS = ["seg_newbie", "seg_channel", "seg_history", "seg_recency"]
EXPLORATORY = "seg_bought"  # added by us, not in the brief's list, so kept outside the corrected family
OUTCOMES = ["spend", "visit"]  # spend is what we want to rank on; visit has far more signal
SCORE_NAMES = [f"{arm}_{outcome}" for outcome in OUTCOMES for arm in TREATMENTS]
GRID = np.linspace(0, 1, 101)


# --- segments ---------------------------------------------------------------------------------------

def interaction_test(diffs, ses) -> tuple[float, float]:
    """Wald test that all segment effects are equal (Cochran's Q). Segments share no customers, so the estimates
    are independent and this equals the robust treatment x segment interaction test in a saturated regression."""
    d, w = np.asarray(diffs, float), 1 / np.asarray(ses, float) ** 2
    q = np.sum(w * (d - np.sum(w * d) / w.sum()) ** 2)
    return float(q), float(stats.chi2.sf(q, len(d) - 1))


def segment_effects(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    effects, tests = [], []
    for metric in OUTCOMES:
        for arm in TREATMENTS:
            for segment in [*SEGMENTS, EXPLORATORY]:
                rows = []
                for level, g in df.groupby(segment):
                    t, c = g.loc[g["arm"] == arm, metric], g.loc[g["arm"] == "control", metric]
                    rows.append({"metric": metric, "treatment": arm, "segment": segment, "level": level,
                                 "n": len(t) + len(c), "control_mean": c.mean(), **welch(t, c)})
                effects += rows
                q, p = interaction_test([r["diff"] for r in rows], [r["se"] for r in rows])
                tests.append({"metric": metric, "treatment": arm, "segment": segment,
                              "prespecified": segment != EXPLORATORY, "q": q, "p_value": p})
    tests = pd.DataFrame(tests)
    family = tests["prespecified"]
    tests.loc[family, "holm"] = holm(tests.loc[family, "p_value"])
    tests.loc[family, "bh"] = benjamini_hochberg(tests.loc[family, "p_value"])
    return pd.DataFrame(effects), tests


# --- T-learner --------------------------------------------------------------------------------------

def features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df[COVARIATES], dtype=float)


def arm_predictions(train: pd.DataFrame, test: pd.DataFrame, outcome: str, seed: int) -> dict[str, np.ndarray]:
    """Predicted outcome for every test customer under each arm, from one model per arm.

    Shallow, slow-learning trees with large leaves: each arm has only about 60 to 130 buyers in the training half.
    """
    x_train, x_test, predicted = features(train), features(test), {}
    for arm in ["control", *TREATMENTS]:
        rows = (train["arm"] == arm).to_numpy()
        model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100,
                                              min_samples_leaf=200, early_stopping=False, random_state=seed)
        predicted[arm] = model.fit(x_train[rows], train.loc[rows, outcome]).predict(x_test)
    return predicted


def t_learner_scores(train: pd.DataFrame, test: pd.DataFrame, seed: int) -> np.ndarray:
    """Uplift = predicted outcome if e-mailed minus predicted outcome if not."""
    columns = []
    for outcome in OUTCOMES:
        predicted = arm_predictions(train, test, outcome, seed)
        columns += [predicted[arm] - predicted["control"] for arm in TREATMENTS]
    return np.column_stack(columns)  # same order as SCORE_NAMES


def _curve(y, t, w) -> np.ndarray:
    """Qini curve for customers already sorted from highest to lowest score."""
    n_t = np.cumsum(w * t)
    n_c = np.cumsum(w) - n_t
    # Avoid 0/0 at the very top of the ranking; the curve starts at zero anyway
    gain_t = np.cumsum(w * y * t)
    gain = gain_t - (np.cumsum(w * y) - gain_t) * n_t / np.maximum(n_c, 1)
    share = (n_t + n_c) / (n_t[-1] + n_c[-1])
    return np.interp(GRID, np.r_[0, share], np.r_[0, gain / n_t[-1]])


def _ranked(y, treated, score):
    order = np.argsort(-np.asarray(score), kind="stable")
    return np.asarray(y, float)[order], np.asarray(treated, float)[order], order


def qini_curve(y, treated, score) -> np.ndarray:
    """Extra outcome per customer in the population when e-mailing the top share GRID, ranked by score.

    At share 1 the curve equals the average treatment effect.
    """
    y, t, _ = _ranked(y, treated, score)
    return _curve(y, t, np.ones(len(y)))


def qini_coefficient(curve: np.ndarray) -> float:
    """Area between the curve and the straight line of random targeting. Zero means the ranking is useless."""
    return float(np.trapezoid(curve - GRID * curve[-1], GRID))


def qini_bootstrap(y, treated, score, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Poisson(1) weights approximate resampling customers. The model stays fixed, so training noise is excluded."""
    y, t, order = _ranked(y, treated, score)
    return np.array([_curve(y, t, rng.poisson(1, len(y))[order]) for _ in range(reps)])


def _one_split(df: pd.DataFrame, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    train, test = train_test_split(np.arange(len(df)), test_size=test_size, stratify=df["arm"], random_state=seed)
    return test, t_learner_scores(df.iloc[train], df.iloc[test], seed)


def split_scores(df: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Test-row positions and scores for the main split (index 0) and the extra repeats."""
    seeds = [cfg["seed"] + r for r in range(cfg["uplift"]["repeats"] + 1)]
    fits = Parallel(n_jobs=min(4, cpu_count()))(delayed(_one_split)(df, cfg["uplift"]["test_size"], s) for s in seeds)
    return np.array([rows for rows, _ in fits]), np.array([scores for _, scores in fits])


def evaluate(df: pd.DataFrame, rows, scores, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(cfg["seed"])
    summary, curves = [], []
    for j, name in enumerate(SCORE_NAMES):
        arm, trained_on = name.split("_")
        for metric in OUTCOMES:
            coefficients = []
            for r in range(len(rows)):
                test = df.iloc[rows[r]]
                keep = test["arm"].isin([arm, "control"]).to_numpy()
                y, t, s = test.loc[keep, metric].to_numpy(), (test["arm"] == arm).to_numpy()[keep], scores[r][keep, j]
                curve = qini_curve(y, t, s)
                coefficients.append(qini_coefficient(curve))
                if r == 0:
                    boot = qini_bootstrap(y, t, s, 500, rng)
                    low, high = np.quantile([qini_coefficient(b) for b in boot], [0.025, 0.975])
                    band = np.quantile(boot, [0.025, 0.975], axis=0)
                    curves.append(pd.DataFrame({"treatment": arm, "model": trained_on, "metric": metric, "share": GRID,
                                                "gain": curve, "low": band[0], "high": band[1]}))
            repeats = np.array(coefficients[1:])
            summary.append({"treatment": arm, "model": trained_on, "metric": metric, "qini": coefficients[0],
                            "ci_low": low, "ci_high": high, "repeat_median": np.median(repeats),
                            "repeat_min": repeats.min(), "repeat_max": repeats.max(),
                            "repeats_above_zero": (repeats > 0).mean()})
    return pd.DataFrame(summary), pd.concat(curves)


def main() -> None:
    cfg, df = config(), load()
    effects, tests = segment_effects(df)
    rows, scores = split_scores(df, cfg)
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SCORES, rows=rows, scores=scores)
    summary, curves = evaluate(df, rows, scores, cfg)
    outputs = {"segment_effects": effects, "interaction_tests": tests, "qini": summary, "qini_curves": curves}
    for name, table in outputs.items():
        table.to_csv(REPORTS / f"{name}.csv", index=False)
        if name != "qini_curves":
            print(f"\n{name}\n{table.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
