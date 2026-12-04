"""5-min -> 15-min aggregation, matching LargeST's `resample('15T').mean().round(0)`
but keeping missing values as NaN (LargeST then applies `fillna(0)`; we do not)."""
from __future__ import annotations

import numpy as np


def to_15min(x5: np.ndarray, round_values: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate a (T5, N) 5-min array whose first row is at hh:00 into 15-min bins.

    Returns (x15, n_obs): x15 is float32 (T5/3, N), the mean of the observed 5-min values in
    each bin (NaN if none observed); n_obs is uint8, how many of the 3 values were observed.
    """
    t5, n = x5.shape
    if t5 % 3:
        raise ValueError(f"5-min length {t5} is not divisible by 3")
    b = x5.reshape(t5 // 3, 3, n)
    obs = ~np.isnan(b)
    n_obs = obs.sum(1).astype(np.uint8)
    s = np.where(obs, b, 0).sum(1, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / n_obs
    m[n_obs == 0] = np.nan
    if round_values:
        # pandas .round(0) uses round-half-to-even, as does np.round
        m = np.round(m)
    return m.astype(np.float32), n_obs
