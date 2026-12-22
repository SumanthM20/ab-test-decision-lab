import numpy as np
import pytest

from src.peeking import (
    aa_z_scores,
    boundary,
    crossing_probabilities,
    obrien_fleming_shape,
    pocock_shape,
)


@pytest.mark.parametrize("looks, expected", [(1, 0.05), (2, 0.083), (5, 0.142), (10, 0.193)])
def test_naive_inflation_matches_published_values(looks, expected):
    """Armitage, McPherson and Rowe (1969)."""
    assert crossing_probabilities(np.full(looks, 1.96)).sum() == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("looks, pocock, obf", [(2, 2.178, 1.977), (5, 2.413, 2.040), (10, 2.555, 2.087)])
def test_boundaries_match_published_tables(looks, pocock, obf):
    """Jennison and Turnbull (2000), tables 2.1 and 2.3, two-sided alpha 0.05."""
    assert boundary(pocock_shape(looks))[-1] == pytest.approx(pocock, abs=0.002)
    assert boundary(obrien_fleming_shape(looks))[-1] == pytest.approx(obf, abs=0.002)


def test_simulated_aa_tests_inflate_and_boundary_repairs_them():
    rng = np.random.default_rng(0)
    z = np.abs(aa_z_scores(rng.random(4000) < 0.15, looks=5, sims=4000, rng=rng))
    assert (z[:, -1] > 1.96).mean() == pytest.approx(0.05, abs=0.015)
    assert (z > 1.96).any(axis=1).mean() == pytest.approx(0.142, abs=0.02)
    assert (z > boundary(obrien_fleming_shape(5))).any(axis=1).mean() == pytest.approx(0.05, abs=0.015)
