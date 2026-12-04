"""Masked point and probabilistic metrics (numpy). NaN in the target = missing, excluded everywhere.

Conventions
- Quantile forecasts q have a trailing axis of length Q matching `levels` (ascending).
- Central (1 - a) interval: lower = q at a/2, upper = q at 1 - a/2 (80%: 0.1/0.9, 90%: 0.05/0.95).
- CRPS is approximated by the quantile score: 2 * mean over levels of the pinball loss
  (exact for a dense, evenly spaced grid; with 7 levels it is a coarse but consistent approximation,
  used identically for every model).
- Winkler (interval) score for a (1 - a) interval: width + (2/a)(l - y)1{y<l} + (2/a)(y - u)1{y>u}.
All functions return sums and counts (`*_sum`, `n`) where aggregation over groups is needed, so
results can be accumulated over chunks and combined exactly.
"""
from __future__ import annotations

import numpy as np

LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def pinball(q: np.ndarray, y: np.ndarray, levels=LEVELS) -> np.ndarray:
    """Pinball loss per element and level: shape q.shape. NaN where y is NaN."""
    lv = np.asarray(levels, dtype=np.float64)
    d = y[..., None].astype(np.float64) - q.astype(np.float64)
    return np.maximum(lv * d, (lv - 1.0) * d)


def interval_stats(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    """Elementwise covered (0/1), width and Winkler score; NaN where y is NaN."""
    m = ~np.isnan(y)
    yy = np.where(m, y, 0.0)
    cov = ((yy >= lo) & (yy <= hi)).astype(np.float64)
    width = (hi - lo).astype(np.float64)
    wink = width + (2.0 / alpha) * (np.maximum(lo - yy, 0) + np.maximum(yy - hi, 0))
    nan = np.where(m, 1.0, np.nan)
    return {"cov": cov * nan, "width": width * nan, "winkler": wink * nan}


def central(q: np.ndarray, alpha: float, levels=LEVELS) -> tuple[np.ndarray, np.ndarray]:
    lv = list(np.round(levels, 6))
    return q[..., lv.index(round(alpha / 2, 6))], q[..., lv.index(round(1 - alpha / 2, 6))]


def elementwise(q: np.ndarray, y: np.ndarray, levels=LEVELS, intervals=(0.2, 0.1),
                bounds: dict | None = None) -> dict[str, np.ndarray]:
    """All metrics per element (NaN where y missing).

    q: (..., Q) quantiles; y: (...). `bounds` may override the central intervals, e.g. after conformal
    calibration: {0.1: (lo, hi), 0.2: (lo, hi)}.
    """
    med = q[..., list(np.round(levels, 6)).index(0.5)].astype(np.float64)
    ae = np.abs(y - med)
    out = {"ae": ae, "se": ae ** 2, "crps": 2.0 * np.mean(pinball(q, y, levels), axis=-1)}  # NaN where y missing
    out["crps"] = np.where(np.isnan(y), np.nan, out["crps"])
    for a in intervals:
        lo, hi = (bounds or {}).get(a) or central(q, a, levels)
        s = interval_stats(lo, hi, y, a)
        k = int(round((1 - a) * 100))
        out[f"cov{k}"], out[f"width{k}"], out[f"winkler{k}"] = s["cov"], s["width"], s["winkler"]
    return out


def reduce(el: dict[str, np.ndarray], axis=None) -> dict[str, np.ndarray]:
    """Sum and count over `axis` (NaN-aware), for exact accumulation. Returns {name_sum, n}."""
    any_key = next(iter(el))
    n = np.sum(~np.isnan(el[any_key]), axis=axis)
    out = {"n": n}
    for k, v in el.items():
        out[f"{k}_sum"] = np.nansum(v, axis=axis)
    return out


def finalize(acc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Turn accumulated sums into means; RMSE from squared error."""
    n = np.asarray(acc["n"], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {k[:-4]: np.asarray(v, dtype=np.float64) / n for k, v in acc.items() if k.endswith("_sum")}
    out["rmse"] = np.sqrt(out.pop("se"))
    out["n"] = n
    return out


def add(acc: dict | None, part: dict) -> dict:
    if acc is None:
        return {k: np.array(v, dtype=np.float64) for k, v in part.items()}
    for k, v in part.items():
        acc[k] = acc[k] + v
    return acc
