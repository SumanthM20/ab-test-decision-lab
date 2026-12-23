import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.power import NormalIndPower

from src.design import mde, mde_from_se, power_at, sample_size, smd, srm_test


def test_srm_known_value():
    # (60-50)^2/50 * 2 = 4.0, and P(chi2_1 > 4) = 0.0455
    chi2, p = srm_test([60, 40])
    assert chi2 == pytest.approx(4.0)
    assert p == pytest.approx(0.0455, abs=1e-4)


def test_srm_catches_customers_missing_from_one_arm():
    assert srm_test([21333, 21333, 21334])[1] > 0.99
    assert srm_test([21333, 21333, 20400])[1] < 0.001


def test_srm_respects_planned_unequal_split():
    assert srm_test([900, 100], [0.9, 0.1])[1] == pytest.approx(1.0)


def test_smd_known_value():
    assert smd([1, 2, 3], [0, 1, 2]) == pytest.approx(1.0)


def test_sample_size_matches_statsmodels_and_inverts_mde():
    n = sample_size(sd=2.0, effect=0.1)
    reference = NormalIndPower().solve_power(effect_size=0.05, alpha=0.05, power=0.8)
    assert n == pytest.approx(reference, abs=1)
    assert mde(2.0, n) == pytest.approx(0.1, rel=1e-3)


def test_mde_from_se_matches_planning_only_when_variances_are_equal():
    n = 1000
    assert mde_from_se(np.sqrt(3.0**2 / n + 3.0**2 / n)) == pytest.approx(mde(3.0, n))
    assert mde_from_se(np.sqrt(3.0**2 / n + 5.0**2 / n)) > mde(3.0, n)


def test_power_at_known_values():
    assert power_at(0, 1) == pytest.approx(0.05)
    assert power_at(1.959964, 1) == pytest.approx(0.50, abs=1e-3)
    assert power_at(mde_from_se(0.13), 0.13) == pytest.approx(0.80, abs=1e-3)


def test_power_is_80_percent_at_the_mde():
    rng = np.random.default_rng(1)
    n, sims = 400, 4000
    effect = mde(1.0, n)
    a, b = rng.normal(0, 1, (sims, n)), rng.normal(effect, 1, (sims, n))
    rejected = stats.ttest_ind(b, a, axis=1, equal_var=False).pvalue < 0.05
    assert rejected.mean() == pytest.approx(0.80, abs=0.025)
