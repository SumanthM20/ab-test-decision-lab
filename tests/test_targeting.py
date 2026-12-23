import numpy as np
import pandas as pd
import pytest

import src.targeting as targeting
from src.data import prepare
from src.targeting import (
    ARMS,
    BENCHMARK,
    CONTROL,
    MENS,
    MODEL,
    RULE,
    WOMENS,
    aipw_scores,
    compare,
    cost_curve,
    cross_fit,
    run,
    value,
)


def simulate(rng, n, lift_x, lift_not_x):
    """x is a known customer type. Each lift is the extra spend from (mens, womens)."""
    x = rng.random(n) < 0.5
    arm = rng.integers(0, 3, n)
    extra = np.where(x[:, None], [0, *lift_x], [0, *lift_not_x])
    spend = rng.exponential(1, n) + extra[np.arange(n), arm]
    return x, np.array(ARMS)[arm], spend


def experiment(raw, mens_lift, womens_lift, seed):
    """Hillstrom-shaped data. Lifts are (for womens-only buyers, for everyone else)."""
    df = prepare(pd.concat([raw] * 2, ignore_index=True))
    womens_only = df["seg_bought"] == "womens only"
    lift = np.select([df["arm"] == "mens", df["arm"] == "womens"],
                     [np.where(womens_only, *mens_lift), np.where(womens_only, *womens_lift)], 0.0)
    df["spend"] = np.random.default_rng(seed).exponential(2, len(df)) + lift
    return df


@pytest.mark.parametrize("bad_model", [False, True])
def test_aipw_recovers_the_truth_and_covers_it_even_with_a_wrong_model(bad_model):
    rng = np.random.default_rng(0)
    hits, estimates = 0, []
    truth = 1000 * 0.5 * (0.5 * (3 - 2))  # margin 0.5, half the customers gain $1 from switching to womens
    for _ in range(600):
        x, arm, spend = simulate(rng, 3000, lift_x=(2, 3), lift_not_x=(2, 0))
        right = 1 + np.where(x[:, None], [0, 2, 3], [0, 2, 0])
        predicted = rng.normal(5, 3, (3000, 3)) if bad_model else right.astype(float)
        r = value(aipw_scores(spend, arm, predicted), np.where(x, WOMENS, MENS), MENS, margin=0.5, cost=0.1)
        hits += r["ci_low"] < truth < r["ci_high"]
        estimates.append(r["profit"])
    assert np.mean(estimates) == pytest.approx(truth, abs=4 * np.std(estimates) / np.sqrt(600))
    assert hits / 600 == pytest.approx(0.95, abs=0.03)


def test_no_customer_is_scored_by_a_model_that_saw_them(raw, monkeypatch):
    df, seen = prepare(raw), []

    def spy(train, test, outcome, seed):
        assert not set(train.index) & set(test.index)
        seen.extend(test.index)
        return {a: np.zeros(len(test)) for a in ARMS}

    monkeypatch.setattr(targeting, "arm_predictions", spy)
    predictions, _ = cross_fit(df, folds=5, seed=1)
    assert sorted(seen) == sorted([*df.index] * 2)  # once per outcome
    assert not np.isnan(predictions["spend"]).any()


def test_personalising_wins_when_it_is_truly_best(raw):
    table = run(experiment(raw, (0.0, 2.0), (2.0, 0.0), seed=1), 5, 1, margin=0.4, cost=0.01)[0].set_index("policy")
    assert table.loc[[MODEL, RULE], "win"].all()
    share = (prepare(raw)["seg_bought"] == "womens only").mean()
    truth = 1000 * 0.4 * 2.0 * share
    assert table.loc[RULE, "vs_mens_all_profit"] == pytest.approx(truth, abs=4 * table.loc[RULE, "vs_mens_all_se"])


def test_nothing_wins_when_mens_to_everyone_is_truly_best(raw):
    table = run(experiment(raw, (2.0, 2.0), (1.0, 1.0), seed=2), 5, 1, margin=0.4, cost=0.01)[0]
    assert not table["win"].any()


def test_false_wins_stay_rare_when_challengers_are_exactly_as_good():
    """The hardest null: both e-mails work equally well, so every challenger ties with the benchmark."""
    rng, wins = np.random.default_rng(3), 0
    for _ in range(1500):
        x, arm, spend = simulate(rng, 1500, lift_x=(1, 1), lift_not_x=(1, 1))
        other = rng.random(1500) < 0.5
        policies = {BENCHMARK: MENS, MODEL: np.where(other, WOMENS, MENS), RULE: np.where(x, WOMENS, MENS)}
        wins += compare(aipw_scores(spend, arm, np.zeros((1500, 3))), policies, 0.4, 0.01)["win"].any()
    assert wins / 1500 < 0.05


def test_crossover_cost_matches_the_known_value():
    rng = np.random.default_rng(4)
    x, arm, spend = simulate(rng, 200_000, lift_x=(1.0, 0), lift_not_x=(0.2, 0))
    policies = {BENCHMARK: MENS, "Mens to top half (spend model)": np.where(x, MENS, CONTROL)}
    curve, crossings = cost_curve(aipw_scores(spend, arm, np.ones((len(x), 3))), policies, margin=0.5)
    found = crossings.set_index(["policy", "other"])["crossover_cost"]
    # Mens to all breaks even at 0.5 * 0.6 = 0.30; mailing the weak half stops paying at 0.5 * 0.2 = 0.10
    assert found[BENCHMARK, "No e-mail"] == pytest.approx(0.30, abs=0.02)
    assert found[BENCHMARK, "Mens to top half (spend model)"] == pytest.approx(0.10, abs=0.03)
    assert curve["cost_per_email"].max() == 0.5
