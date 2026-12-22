"""What repeated looks do to false positives, and a group-sequential boundary that fixes it."""

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.data import REPORTS, config, load

NODES, WEIGHTS = np.polynomial.legendre.leggauss(120)


def crossing_probabilities(z_bounds, drift: float = 0.0) -> np.ndarray:
    """P(first |z| > bound happens at look k) for equally spaced looks (Armitage-McPherson-Rowe recursion).

    With no effect the running sum gains an independent N(0, 1) step per look. Track the density of tests that
    have not stopped yet and, at each look, count the part that lands outside the boundary. `drift` is the
    expected step per look when there is a real effect.
    """
    bounds = np.asarray(z_bounds, float) * np.sqrt(np.arange(1, len(z_bounds) + 1))  # z scale -> running sum
    points, mass = np.zeros(1), np.ones(1)  # everything starts at zero
    out = []
    for b in bounds:
        stay = stats.norm.cdf(b - points - drift) - stats.norm.cdf(-b - points - drift)
        out.append(np.sum(mass * (1 - stay)))
        new_points = b * NODES
        density = stats.norm.pdf(new_points[:, None] - points[None, :] - drift) @ mass
        points, mass = new_points, density * b * WEIGHTS
    return np.array(out)


def pocock_shape(looks: int) -> np.ndarray:
    return np.ones(looks)


def obrien_fleming_shape(looks: int) -> np.ndarray:
    return np.sqrt(looks / np.arange(1, looks + 1))


def boundary(shape: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Scale the shape so the total false positive rate over all looks is exactly alpha."""
    c = optimize.brentq(lambda c: crossing_probabilities(c * shape).sum() - alpha, 1.5, 5)
    return c * shape


def aa_z_scores(outcomes, looks: int, sims: int, rng: np.random.Generator) -> np.ndarray:
    """Shuffle real control customers into two fake arms; return the z score at each equally spaced look."""
    x = np.asarray(outcomes, float)
    block = len(x) // (2 * looks)
    x = x[: 2 * looks * block]
    sums = np.array([rng.permutation(x).reshape(2, looks, block).sum(axis=2) for _ in range(sims)]).cumsum(axis=2)
    n = block * np.arange(1, looks + 1)
    pooled = sums.sum(axis=1) / (2 * n)
    return (sums[:, 0] - sums[:, 1]) / n / np.sqrt(pooled * (1 - pooled) * 2 / n)


def false_positive_table(outcomes, cfg: dict) -> pd.DataFrame:
    looks, sims, alpha = cfg["peeking"]["looks"], cfg["peeking"]["simulations"], cfg["alpha"]
    most = max(looks)
    z = np.abs(aa_z_scores(outcomes, most, sims, np.random.default_rng(cfg["seed"])))
    naive = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for k in looks:
        seen = z[:, most // k - 1 :: most // k]  # k equally spaced looks, the last at full sample
        obf = boundary(obrien_fleming_shape(k), alpha)
        rows.append({"looks": k,
                     "naive_simulated": (seen > naive).any(axis=1).mean(),
                     "naive_theory": crossing_probabilities(np.full(k, naive)).sum(),
                     "obrien_fleming_simulated": (seen > obf).any(axis=1).mean(),
                     "obrien_fleming_final_z": obf[-1]})
    return pd.DataFrame(rows).assign(simulations=sims)


def cost_of_looking(looks: int, alpha: float, power: float) -> pd.DataFrame:
    """Power and expected sample size when the true effect is one a single-look test detects with `power`."""
    drift = (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) / np.sqrt(looks)
    rows = []
    for name, bounds in [("O'Brien-Fleming", boundary(obrien_fleming_shape(looks), alpha)),
                         ("Pocock", boundary(pocock_shape(looks), alpha))]:
        stop = crossing_probabilities(bounds, drift)
        average = (stop @ np.arange(1, looks + 1) + (1 - stop.sum()) * looks) / looks
        rows.append({"design": name, "looks": looks, "power": stop.sum(), "average_share_of_sample_used": average})
    return pd.DataFrame(rows)


def main() -> None:
    cfg, df = config(), load()
    k, alpha = cfg["peeking"]["planned_looks"], cfg["alpha"]
    outputs = {"peeking": false_positive_table(df.loc[df["arm"] == "control", "visit"], cfg),
               "peeking_boundary": pd.DataFrame({"look": np.arange(1, k + 1), "naive": stats.norm.ppf(1 - alpha / 2),
                                                 "obrien_fleming": boundary(obrien_fleming_shape(k), alpha),
                                                 "pocock": boundary(pocock_shape(k), alpha)}),
               "peeking_cost": cost_of_looking(k, alpha, cfg["power"])}
    for name, table in outputs.items():
        table.to_csv(REPORTS / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
