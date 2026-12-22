import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from src.data import prepare
from src.effects import welch
from src.uplift import SCORE_NAMES, interaction_test, qini_coefficient, qini_curve, t_learner_scores


def simulated(rng, n=40000):
    x = rng.random(n)
    treated = rng.random(n) < 0.5
    y = (rng.random(n) < 0.1 + 0.2 * x * treated).astype(float)  # uplift grows with x, average 0.10
    return x, treated, y


def test_interaction_test_matches_robust_regression():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": rng.integers(0, 3, 3000), "t": rng.integers(0, 2, 3000)})
    df["y"] = rng.normal(0, 1 + df["g"]) + df["t"] * df["g"] * 0.1
    parts = [welch(g.loc[g.t == 1, "y"], g.loc[g.t == 0, "y"]) for _, g in df.groupby("g")]
    q, p = interaction_test([r["diff"] for r in parts], [r["se"] for r in parts])
    fit = smf.ols("y ~ t * C(g)", df).fit(cov_type="HC2")
    wald = fit.wald_test("t:C(g)[T.1] = 0, t:C(g)[T.2] = 0", use_f=False, scalar=True)
    assert q == pytest.approx(float(wald.statistic), rel=1e-6)
    assert p == pytest.approx(float(wald.pvalue), rel=1e-6)


def test_qini_curve_ends_at_the_average_effect():
    x, treated, y = simulated(np.random.default_rng(1))
    curve = qini_curve(y, treated, x)
    assert curve[0] == 0
    assert curve[-1] == pytest.approx(y[treated].mean() - y[~treated].mean())


def test_qini_rewards_good_ranking_only():
    rng = np.random.default_rng(2)
    x, treated, y = simulated(rng)
    good = qini_coefficient(qini_curve(y, treated, x))
    # Truth: gain(s) = 0.2 * (s - s^2 / 2), minus the line 0.1 * s, integrates to 1/60
    assert good == pytest.approx(1 / 60, abs=0.004)
    assert qini_coefficient(qini_curve(y, treated, -x)) == pytest.approx(-1 / 60, abs=0.004)
    assert abs(qini_coefficient(qini_curve(y, treated, rng.random(len(x))))) < 0.005


def test_t_learner_finds_a_planted_effect(raw):
    df = prepare(pd.concat([raw] * 3, ignore_index=True))
    rng = np.random.default_rng(3)
    base = 0.1 + 0.4 * ((df["arm"] == "mens") & (df["mens"] == 1))
    df["visit"] = (rng.random(len(df)) < base).astype(int)
    scores = pd.DataFrame(t_learner_scores(df, df, seed=0), columns=SCORE_NAMES)
    assert scores.loc[df["mens"] == 1, "mens_visit"].mean() == pytest.approx(0.4, abs=0.05)
    assert abs(scores.loc[df["mens"] == 0, "mens_visit"].mean()) < 0.05
