import numpy as np
import pytest

from src.decision import profit_contrast, top_share
from src.effects import welch


def experiment(rng, n=60000):
    arm = rng.choice(["control", "mens", "womens"], n).astype(object)
    x = rng.random(n) < 0.5
    # Mens adds $2 when x, nothing otherwise. Womens adds $1 to everyone.
    spend = rng.exponential(1, n) + 2 * ((arm == "mens") & x) + 1 * (arm == "womens")
    return arm, x, spend


def test_everyone_policy_is_margin_times_lift_minus_cost():
    arm, _, spend = experiment(np.random.default_rng(0))
    lift = welch(spend[arm == "mens"], spend[arm == "control"])
    r = profit_contrast(arm, spend, "mens", "control", margin=0.4, cost=0.01)
    assert r["profit"] == pytest.approx(1000 * (0.4 * lift["diff"] - 0.01))
    assert r["se"] == pytest.approx(1000 * 0.4 * lift["se"])


def test_known_policy_values_are_recovered():
    arm, x, spend = experiment(np.random.default_rng(1))
    targeted = np.where(x, "mens", "control")
    personal = np.where(x, "mens", "womens")
    # Truth at margin 0.5, cost 0.10: targeted = 0.5 * (0.5*2 - 0.1) = 0.45; personal = 0.5*0.9 + 0.5*0.4 = 0.65
    for policy, truth in [(targeted, 450), (personal, 650)]:
        r = profit_contrast(arm, spend, policy, "control", margin=0.5, cost=0.1)
        assert r["profit"] == pytest.approx(truth, abs=4 * r["se"])
    # Against everyone, targeting only saves the cost of the pointless half: 0.5 * 0.1 = 0.05
    r = profit_contrast(arm, spend, targeted, "mens", margin=0.5, cost=0.1)
    assert r["profit"] == pytest.approx(50, abs=4 * r["se"])


def test_identical_policies_differ_by_exactly_zero():
    arm, _, spend = experiment(np.random.default_rng(2), 300)
    assert profit_contrast(arm, spend, "mens", "mens", 0.4, 0.01)["profit"] == 0


def test_top_share():
    assert top_share([1, 9, 5, 7], 0.5).tolist() == [False, True, False, True]
