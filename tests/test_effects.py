import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.effects import (
    benjamini_hochberg,
    bootstrap_ci,
    bootstrap_means,
    cuped,
    holm,
    regression_adjusted,
    relative_lift,
    welch,
)


def zero_heavy(rng, n, rate, mean):
    return np.where(rng.random(n) < rate, rng.gamma(2, mean / 2, n), 0.0)


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    t, c = rng.normal(1, 3, 50), rng.normal(0, 1, 80)
    ours, ref = welch(t, c), stats.ttest_ind(t, c, equal_var=False)
    assert ours["p_value"] == pytest.approx(ref.pvalue)
    assert (ours["ci_low"], ours["ci_high"]) == pytest.approx(tuple(ref.confidence_interval()))


def test_welch_covers_the_truth_on_zero_heavy_spend():
    """The claim behind using a t-interval on spend: about 95% coverage at this skew and sample size."""
    rng = np.random.default_rng(2)
    truth = 0.0125 * 114 - 0.0057 * 114
    hits = 0
    for _ in range(1000):
        r = welch(zero_heavy(rng, 21306, 0.0125, 114), zero_heavy(rng, 21306, 0.0057, 114))
        hits += r["ci_low"] < truth < r["ci_high"]
    assert hits / 1000 == pytest.approx(0.95, abs=0.02)


def test_relative_lift_known_value():
    r = relative_lift(np.repeat([0, 1], [80, 20]), np.repeat([0, 1], [90, 10]))
    assert r["lift"] == pytest.approx(1.0)
    assert r["lift_low"] < 1.0 < r["lift_high"]


def test_fast_bootstrap_matches_row_resampling():
    rng = np.random.default_rng(3)
    x = zero_heavy(rng, 2000, 0.05, 100)
    fast = bootstrap_means(x, 5000, rng)
    slow = np.array([rng.choice(x, len(x)).mean() for _ in range(5000)])
    assert fast.mean() == pytest.approx(x.mean(), rel=0.02)
    assert fast.std() == pytest.approx(slow.std(), rel=0.06)


def test_bootstrap_agrees_with_welch_when_n_is_large():
    rng = np.random.default_rng(4)
    t, c = zero_heavy(rng, 20000, 0.012, 110), zero_heavy(rng, 20000, 0.006, 110)
    boot, w = bootstrap_ci(t, c, 5000, rng), welch(t, c)
    assert boot["boot_low"] == pytest.approx(w["ci_low"], abs=0.1 * w["se"] * 4)
    assert boot["boot_high"] == pytest.approx(w["ci_high"], abs=0.1 * w["se"] * 4)


def test_cuped_removes_rho_squared_and_keeps_the_effect():
    rng = np.random.default_rng(5)
    n, rho, effect = 40000, 0.7, 0.2
    x = rng.normal(size=n)
    treated = rng.random(n) < 0.5
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n) + effect * treated
    adj = cuped(y, x)
    raw, cut = welch(y[treated], y[~treated]), welch(adj[treated], adj[~treated])
    assert 1 - (cut["se"] / raw["se"]) ** 2 == pytest.approx(rho**2, abs=0.02)
    assert cut["diff"] == pytest.approx(effect, abs=4 * cut["se"])
    assert adj.mean() == pytest.approx(y.mean())


def test_regression_adjustment_agrees_with_cuped_on_one_covariate():
    rng = np.random.default_rng(6)
    x = rng.normal(size=20000)
    treated = rng.random(20000) < 0.5
    y = 0.6 * x + rng.normal(size=20000) + 0.1 * treated
    adj = cuped(y, x)
    a, b = regression_adjusted(y, treated, pd.DataFrame({"x": x})), welch(adj[treated], adj[~treated])
    assert a["diff"] == pytest.approx(b["diff"], abs=1e-3)
    assert a["se"] == pytest.approx(b["se"], rel=0.01)


def test_corrections_known_values_and_statsmodels():
    p = [0.01, 0.04, 0.03, 0.005]
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert benjamini_hochberg(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    random_p = np.random.default_rng(7).random(25) ** 3
    assert holm(random_p) == pytest.approx(multipletests(random_p, method="holm")[1])
    assert benjamini_hochberg(random_p) == pytest.approx(multipletests(random_p, method="fdr_bh")[1])


def test_holm_controls_family_wise_error_under_the_null():
    p = np.random.default_rng(8).random((4000, 6))
    assert (p < 0.05).any(axis=1).mean() > 0.2
    assert np.mean([(holm(row) < 0.05).any() for row in p]) == pytest.approx(0.05, abs=0.012)
