"""Small synthetic experiment with the Hillstrom columns, so tests and CI never need the download."""

import numpy as np
import pandas as pd
import pytest

from src.data import ARMS, HISTORY_BOUNDS


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 6000
    history = np.round(rng.gamma(1.5, 160, n) + 1, 2)
    edges = [low for low, _ in HISTORY_BOUNDS.values()] + [np.inf]
    mens = rng.integers(0, 2, n)
    segment = rng.permutation(np.repeat(list(ARMS), n // 3))
    visit = rng.random(n) < 0.10 + 0.08 * (segment != "No E-Mail")
    conversion = visit & (rng.random(n) < 0.3)
    return pd.DataFrame({
        "recency": rng.integers(1, 13, n),
        "history_segment": pd.cut(history, edges, labels=list(HISTORY_BOUNDS)).astype(str),
        "history": history,
        "mens": mens,
        "womens": np.where(mens == 0, 1, rng.integers(0, 2, n)),
        "zip_code": rng.choice(["Urban", "Surburban", "Rural"], n),
        "newbie": rng.integers(0, 2, n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n),
        "segment": segment,
        "visit": visit.astype(int),
        "conversion": conversion.astype(int),
        "spend": np.where(conversion, np.round(rng.gamma(2, 50, n) + 1, 2), 0.0),
    })
