"""Conformal calibration of quantile forecasts, offline and online, with delayed feedback.

Everything works on one forecast horizon at a time, for N sensors:
  calibration set : qlo_c, qhi_c, y_c  (Tc, N)
  test stream     : qlo, qhi, y        (T, N), consecutive forecast origins in time order
The conformity score is the CQR score (Romano et al. 2019): s = max(qlo - y, y - qhi). A correction c is
added on both sides: [qlo - c, qhi + c]. NaN targets are missing: they give no score and no feedback.

Delayed feedback: the target of origin t at horizon h is observed h steps later, so its coverage error
can update the method only from stream position t + h on (`delay=h`). `delay=1` reproduces the usual,
optimistic "label arrives immediately" setting.

Methods (all return lo, hi of shape (T, N), plus a dict of diagnostics):
  split_cqr          static correction from the calibration set; scope "global" or "node"
  aci                Adaptive Conformal Inference (Gibbs & Candès 2021) on calibration-score quantiles;
                     scope "global" (one alpha per horizon) or "node" (one per sensor)
  graph_pooled_aci   per-node ACI whose feedback mixes the node's own error with its neighbours'
                     (row-normalised adjacency) and the global error: weights (1-ln-lg, ln, lg).
                     ln = lg = 0 is per-node ACI; lg = 1 is global ACI. Our hypothesis (plan §3).
  dtaci              per-node ACI with a dynamically chosen learning rate (DtACI, Gibbs & Candès 2022,
                     expert weighting over a grid of rates). Used as the "CONTINA-style per-node ACI with
                     dynamic learning rate" baseline; it is our approximation, not CONTINA's code.
  quantile_tracker   conformal P-control / quantile tracking (Angelopoulos, Candès & Tibshirani 2023):
                     c_{t+1} = c_t + eta (err_t - alpha), eta scaled per node by the calibration-score range.
"""
from __future__ import annotations

import numpy as np


def cqr_scores(qlo: np.ndarray, qhi: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.maximum(qlo - y, y - qhi).astype(np.float64)


def conformal_quantile(scores: np.ndarray, alpha: float, axis=None) -> np.ndarray:
    """Finite-sample split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score (NaN ignored).
    Returns +inf where n is too small."""
    s = np.sort(np.where(np.isnan(scores), np.inf, scores), axis=axis)
    n = np.sum(~np.isnan(scores), axis=axis)
    k = np.ceil((n + 1) * (1 - alpha)).astype(int) - 1
    if axis is None:
        return np.inf if k >= n else s.ravel()[k]
    k_c = np.clip(k, 0, s.shape[axis] - 1)
    v = np.take_along_axis(s, np.expand_dims(k_c, axis), axis=axis).squeeze(axis)
    return np.where(k >= n, np.inf, v)


def split_cqr(qlo_c, qhi_c, y_c, qlo, qhi, alpha: float, scope: str = "node"):
    s = cqr_scores(qlo_c, qhi_c, y_c)
    c = conformal_quantile(s, alpha, axis=None) if scope == "global" else conformal_quantile(s, alpha, axis=0)
    c = np.broadcast_to(c, qlo.shape[1:])
    return qlo - c, qhi + c, {"correction": np.asarray(c, dtype=np.float64)}


class _CalibCDF:
    """Sorted calibration scores per node (or one pooled column shared by all N nodes).

    quantile(level): finite-sample conformal correction at a per-node coverage level (vectorised).
    beta(score): largest miscoverage level at which `score` would still be covered
                 (share of calibration scores >= score), vectorised with offset-sorted arrays.
    """

    SPAN = 1.0e6                                                           # scores are clipped to +-SPAN/4

    def __init__(self, scores: np.ndarray, n_nodes: int | None = None):
        sc = np.clip(scores.astype(np.float64), -self.SPAN / 4, self.SPAN / 4)
        self.n = np.sum(~np.isnan(sc), axis=0)                            # (C,)
        self.s = np.sort(np.where(np.isnan(sc), np.inf, sc), axis=0)      # (Tc, C), NaN -> inf at the end
        self.C = self.s.shape[1]
        self.N = n_nodes or self.C
        self.col = np.zeros(self.N, dtype=int) if self.C == 1 else np.arange(self.N)
        tc = self.s.shape[0]
        filled = np.where(np.isinf(self.s), self.SPAN / 3, self.s) + np.arange(self.C)[None, :] * self.SPAN
        self.flat = filled.T.ravel()                                       # globally sorted
        self.base = np.arange(self.C) * tc

    def quantile(self, level: np.ndarray):
        n = self.n[self.col]
        k = np.ceil((n + 1) * level).astype(int) - 1
        inf = k >= n                                                      # ACI's infinite-interval case
        k = np.clip(k, 0, np.maximum(n - 1, 0))
        c = self.s[k, self.col]
        return np.where(level <= 0, -np.inf, c), inf

    def beta(self, score: np.ndarray) -> np.ndarray:
        obs = ~np.isnan(score)
        sc = np.clip(np.where(obs, score, 0.0), -self.SPAN / 4, self.SPAN / 4)
        idx = np.searchsorted(self.flat, sc + self.col * self.SPAN, side="left") - self.base[self.col]
        n = self.n[self.col]
        b = 1.0 - np.minimum(idx, n) / np.maximum(n, 1)
        return np.where(obs, b, np.nan)


def _feedback_err(lo, hi, y):
    """Miscoverage indicator (1 = missed), NaN where y missing."""
    m = ~np.isnan(y)
    yy = np.where(m, y, 0.0)
    e = ((yy < lo) | (yy > hi)).astype(np.float64)
    return np.where(m, e, np.nan)


def _pool(err: np.ndarray, P: np.ndarray | None, ln: float, lg: float) -> np.ndarray:
    """Feedback = (1-ln-lg)*own + ln*neighbour mean + lg*global mean, NaN-aware.

    Neighbour mean: row-normalised P over observed neighbours only. Components that are unavailable
    (own target missing, no observed neighbour) are dropped and the remaining weights renormalised.
    NaN if nothing is available."""
    obs = ~np.isnan(err)
    if ln == 0 and lg == 0:
        return err
    e0 = np.where(obs, err, 0.0)
    n_obs = obs.sum()
    g = e0.sum() / n_obs if n_obs else np.nan
    parts, weights = [], []
    if 1 - ln - lg > 0:
        parts.append(e0)
        weights.append(np.where(obs, 1 - ln - lg, 0.0))
    if ln > 0:
        num = P @ e0
        den = P @ obs.astype(np.float64)
        has = den > 0
        parts.append(np.where(has, num / np.where(has, den, 1.0), 0.0))
        weights.append(np.where(has, ln, 0.0))
    if lg > 0 and n_obs:
        parts.append(np.full(err.shape, g))
        weights.append(np.full(err.shape, lg))
    W = np.sum(weights, axis=0)
    out = np.sum([w * p for w, p in zip(weights, parts)], axis=0)
    return np.where(W > 0, out / np.where(W > 0, W, 1.0), np.nan)


def aci(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha: float, gamma: float = 0.005, delay: int = 1,
        scope: str = "node", P: np.ndarray | None = None, ln: float = 0.0, lg: float = 0.0):
    """ACI with delayed feedback. scope="global": one alpha per horizon from pooled feedback (lg=1).
    graph pooling via (P, ln, lg). Correction from per-node (scope node) or pooled calibration scores."""
    T, N = qlo.shape
    s_c = cqr_scores(qlo_c, qhi_c, y_c)
    if scope == "global":
        cdf = _CalibCDF(s_c.reshape(-1, 1), n_nodes=N)                    # one pooled score set
        lg, ln = 1.0, 0.0
    else:
        cdf = _CalibCDF(s_c)
    if P is not None and ln > 0 and not hasattr(P, "tocsr"):
        from scipy.sparse import csr_matrix                                  # road graph: ~25 of 716 neighbours
        P = csr_matrix(P)                                                    # same result, ~28x fewer operations
    a_t = np.full(N, alpha, dtype=np.float64)
    lo = np.empty((T, N), dtype=np.float32)
    hi = np.empty((T, N), dtype=np.float32)
    errs = np.full((T, N), np.nan)
    n_inf = 0
    a_hist = np.empty(T)
    for t in range(T):
        if t - delay >= 0:
            e = _pool(errs[t - delay], P, ln, lg)
            upd = ~np.isnan(e)
            a_t = np.where(upd, a_t + gamma * (alpha - e), a_t)
        c, inf = cdf.quantile(1.0 - a_t)
        n_inf += int(inf.sum())
        lo[t] = qlo[t] - c
        hi[t] = qhi[t] + c
        errs[t] = _feedback_err(lo[t], hi[t], y[t])
        a_hist[t] = a_t.mean()
    return lo, hi, {"share_infinite": n_inf / (T * N), "alpha_mean_path": a_hist, "alpha_final": a_t}


def graph_pooled_aci(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha, P, ln=0.3, lg=0.1, gamma=0.005, delay=1):
    return aci(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha, gamma=gamma, delay=delay, scope="node", P=P, ln=ln, lg=lg)


def dtaci(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha: float, delay: int = 1,
          gammas=(0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128), I: int = 100):
    """Per-node DtACI (Gibbs & Candès 2022, Alg. 1), delayed feedback; output alpha = weighted mean of experts."""
    T, N = qlo.shape
    g = np.asarray(gammas)[:, None]                                       # (K, 1)
    K = len(gammas)
    sigma = 1.0 / (2 * I)
    eta = np.sqrt(3.0 / I) * np.sqrt((np.log(K * I) + 2) / ((1 - alpha) ** 2 * alpha ** 3))
    cdf = _CalibCDF(cqr_scores(qlo_c, qhi_c, y_c))
    ak = np.full((K, N), alpha)                                           # expert alphas
    w = np.ones((K, N)) / K
    hist_a = [None] * T                                                   # experts' alphas used at t
    lo = np.empty((T, N), dtype=np.float32)
    hi = np.empty((T, N), dtype=np.float32)
    scores = np.full((T, N), np.nan)
    n_inf = 0
    for t in range(T):
        if t - delay >= 0:
            s = scores[t - delay]
            obs = ~np.isnan(s)
            if obs.any():
                beta = cdf.beta(s)                                        # (N,)
                a_used = hist_a[t - delay]
                diff = beta[None, :] - a_used
                loss = alpha * diff - np.minimum(0.0, diff)               # pinball at level alpha
                wb = w * np.exp(-eta * np.where(obs[None, :], loss, 0.0))
                wb = wb / wb.sum(0, keepdims=True)
                w = np.where(obs[None, :], (1 - sigma) * wb + sigma / K, w)
                err = (beta[None, :] < a_used).astype(np.float64)          # expert would have missed
                ak = np.where(obs[None, :], ak + g * (alpha - err), ak)
                hist_a[t - delay] = None
        a_t = (w * ak).sum(0)
        hist_a[t] = ak.copy()
        c, inf = cdf.quantile(1.0 - a_t)
        n_inf += int(inf.sum())
        lo[t] = qlo[t] - c
        hi[t] = qhi[t] + c
        scores[t] = cqr_scores(qlo[t], qhi[t], y[t])
    return lo, hi, {"share_infinite": n_inf / (T * N)}


def quantile_tracker(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha: float, lr: float = 0.01, delay: int = 1):
    """Conformal P-control: track the correction directly. Initialised at the per-node split-CQR value;
    step size per node = lr x (spread of calibration scores, 5th-95th percentile)."""
    T, N = qlo.shape
    s_c = cqr_scores(qlo_c, qhi_c, y_c)
    c = conformal_quantile(s_c, alpha, axis=0)
    c = np.where(np.isfinite(c), c, np.nanmax(np.where(np.isfinite(s_c), s_c, np.nan), axis=0))
    c = np.nan_to_num(c, nan=0.0)
    spread = np.nanpercentile(s_c, 95, axis=0) - np.nanpercentile(s_c, 5, axis=0)
    eta = lr * np.nan_to_num(spread, nan=np.nanmedian(spread))
    lo = np.empty((T, N), dtype=np.float32)
    hi = np.empty((T, N), dtype=np.float32)
    errs = np.full((T, N), np.nan)
    for t in range(T):
        if t - delay >= 0:
            e = errs[t - delay]
            c = np.where(np.isnan(e), c, c + eta * (e - alpha))
        lo[t] = qlo[t] - c
        hi[t] = qhi[t] + c
        errs[t] = _feedback_err(lo[t], hi[t], y[t])
    return lo, hi, {"correction_final": c}


def bound_intervals(lo, hi, cap):
    """Make intervals scoreable: clip to the physical range [0, cap] (cap per node, e.g. the training
    maximum), so an infinite interval becomes the whole plausible range and an empty one (lo > hi)
    becomes zero width. Returns lo, hi, share_infinite, share_empty (measured before clipping)."""
    inf = ~np.isfinite(lo) | ~np.isfinite(hi)
    empty = (lo > hi) & ~inf
    lo_b = np.clip(lo, 0.0, cap).astype(np.float32)
    hi_b = np.clip(hi, 0.0, cap).astype(np.float32)
    hi_b = np.maximum(hi_b, lo_b)
    return lo_b, hi_b, float(inf.mean()), float(empty.mean())


def row_normalised(adj: np.ndarray, self_loops: bool = False) -> np.ndarray:
    A = np.asarray(adj, dtype=np.float64).copy()
    if not self_loops:
        np.fill_diagonal(A, 0.0)
    rs = A.sum(1, keepdims=True)
    return np.divide(A, rs, out=np.zeros_like(A), where=rs > 0)
