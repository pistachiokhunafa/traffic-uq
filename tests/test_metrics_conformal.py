import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trafficuq import conformal as cf  # noqa: E402
from trafficuq import metrics as mt  # noqa: E402

Z = {0.05: -1.6449, 0.1: -1.2816, 0.25: -0.6745, 0.5: 0.0, 0.75: 0.6745, 0.9: 1.2816, 0.95: 1.6449}


# ---------------------------------------------------------------- metrics
def test_interval_stats_by_hand():
    lo, hi = np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0])
    y = np.array([5.0, 12.0, np.nan])
    s = mt.interval_stats(lo, hi, y, alpha=0.1)
    assert s["cov"][0] == 1 and s["cov"][1] == 0 and np.isnan(s["cov"][2])
    assert s["winkler"][1] == pytest.approx(10 + (2 / 0.1) * 2)
    assert s["width"][0] == 10 and np.isnan(s["width"][2])


def test_pinball_and_crps_zero_for_perfect_point():
    q = np.full((4, 7), 3.0)
    y = np.full(4, 3.0)
    el = mt.elementwise(q, y)
    assert np.allclose(el["crps"], 0) and np.allclose(el["ae"], 0)


def test_reduce_accumulates_exactly():
    rng = np.random.default_rng(1)
    q = np.sort(rng.normal(size=(50, 6, 7)), axis=-1)
    y = rng.normal(size=(50, 6))
    y[rng.random(y.shape) < 0.2] = np.nan
    full = mt.finalize(mt.reduce(mt.elementwise(q, y), axis=0))
    acc = None
    for k in range(0, 50, 7):
        acc = mt.add(acc, mt.reduce(mt.elementwise(q[k:k + 7], y[k:k + 7]), axis=0))
    part = mt.finalize(acc)
    for key in ("ae", "rmse", "crps", "cov90", "width80"):
        np.testing.assert_allclose(full[key], part[key])


# ---------------------------------------------------------------- conformal basics
def test_conformal_quantile_finite_sample():
    s = np.arange(1, 10, dtype=float)               # n = 9, alpha 0.1 -> ceil(10*0.9) = 9th smallest
    assert cf.conformal_quantile(s, 0.1) == 9
    assert np.isinf(cf.conformal_quantile(s[:5], 0.1))


def test_calib_cdf_quantile_beta_consistent():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(500, 3))
    s[::7, 1] = np.nan
    cdf = cf._CalibCDF(s)
    c, inf = cdf.quantile(np.full(3, 0.9))
    b = cdf.beta(c)
    assert not inf.any()
    assert np.all(b >= 0.09) and np.all(b <= 0.12)           # ~10% of scores are >= the 90% quantile
    pooled = cf._CalibCDF(s[:, :1], n_nodes=3)
    c2, _ = pooled.quantile(np.full(3, 0.9))
    assert np.allclose(c2, c2[0])


def test_pool_renormalises_missing():
    P = cf.row_normalised(np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=float))
    err = np.array([1.0, np.nan, 0.0])
    out = cf._pool(err, P, ln=0.5, lg=0.0)
    # node 0: own 1 (w .5) + neighbours {1: missing} -> no neighbour -> own only
    assert out[0] == pytest.approx(1.0)
    # node 1: own missing -> neighbour mean of {0, 2} = 0.5
    assert out[1] == pytest.approx(0.5)
    assert np.isnan(cf._pool(np.array([np.nan, np.nan, np.nan]), P, 0.5, 0.2)).all()


# ---------------------------------------------------------------- synthetic drift (known answer)
def _stream(T=10000, N=8, shift_at=3000, scale_after=2.0, seed=0):
    rng = np.random.default_rng(seed)
    q = np.array([Z[l] for l in mt.LEVELS])
    sd = np.ones((T, 1)) * np.ones((1, N))
    sd[shift_at:] = scale_after
    y = rng.normal(size=(T, N)) * sd
    qq = np.broadcast_to(q, (T, N, 7))                         # forecasts assume sd = 1 throughout
    yc = rng.normal(size=(2000, N))
    qc = np.broadcast_to(q, (2000, N, 7))
    return qc, yc, qq, y


def _cov(lo, hi, y, sl):
    return float(np.mean((y[sl] >= lo[sl]) & (y[sl] <= hi[sl])))


def test_split_cqr_valid_before_and_undercovers_after_shift():
    qc, yc, q, y = _stream()
    lo, hi, _ = cf.split_cqr(qc[..., 1], qc[..., 5], yc, q[..., 1], q[..., 5], alpha=0.2)
    assert abs(_cov(lo, hi, y, slice(0, 3000)) - 0.8) < 0.03
    assert _cov(lo, hi, y, slice(3000, None)) < 0.6           # N(0,2): P(|z|<1.28/2) ~ 0.48


@pytest.mark.parametrize("delay", [1, 4])
@pytest.mark.parametrize("method", ["aci_node", "aci_global", "graph", "dtaci", "qt"])
def test_online_methods_recover_coverage_after_shift(method, delay):
    qc, yc, q, y = _stream()
    args = (qc[..., 1], qc[..., 5], yc, q[..., 1], q[..., 5], y, 0.2)
    P = cf.row_normalised(np.ones((8, 8)))
    if method == "aci_node":
        lo, hi, _ = cf.aci(*args, gamma=0.01, delay=delay)
    elif method == "aci_global":
        lo, hi, _ = cf.aci(*args, gamma=0.01, delay=delay, scope="global")
    elif method == "graph":
        lo, hi, _ = cf.graph_pooled_aci(*args, P=P, ln=0.4, lg=0.2, gamma=0.01, delay=delay)
    elif method == "dtaci":
        lo, hi, _ = cf.dtaci(*args, delay=delay)
    else:
        lo, hi, _ = cf.quantile_tracker(*args, lr=0.02, delay=delay)
    after = _cov(lo, hi, y, slice(5000, None))                 # allow 2000 steps to adapt
    assert abs(after - 0.8) < 0.04, after


def test_graph_pooled_nests_per_node_and_global():
    qc, yc, q, y = _stream(T=1500)
    args = (qc[..., 1], qc[..., 5], yc, q[..., 1], q[..., 5], y, 0.2)
    P = cf.row_normalised(np.ones((8, 8)))
    lo_a, hi_a, _ = cf.aci(*args, gamma=0.01, delay=2)
    lo_g, hi_g, _ = cf.graph_pooled_aci(*args, P=P, ln=0.0, lg=0.0, gamma=0.01, delay=2)
    np.testing.assert_array_equal(lo_a, lo_g)
    np.testing.assert_array_equal(hi_a, hi_g)
    _, _, d = cf.graph_pooled_aci(*args, P=P, ln=0.0, lg=1.0, gamma=0.01, delay=2)
    assert np.allclose(d["alpha_final"], d["alpha_final"][0])   # global feedback -> same alpha everywhere


def test_delay_means_no_update_before_label_arrives():
    qc, yc, q, y = _stream(T=50)
    args = (qc[..., 1], qc[..., 5], yc, q[..., 1], q[..., 5], y, 0.2)
    lo, hi, _ = cf.aci(*args, gamma=0.5, delay=12)
    assert np.allclose(lo[:12], lo[0]) and not np.allclose(lo[12:20], lo[0])


def test_bound_intervals_caps_infinite_and_empty():
    lo = np.array([[-np.inf, 5.0, 3.0]]); hi = np.array([[np.inf, 4.0, 8.0]])
    cap = np.array([100.0, 100.0, 6.0])
    l, h, sinf, semp = cf.bound_intervals(lo, hi, cap)
    assert l.tolist() == [[0.0, 5.0, 3.0]] and h.tolist() == [[100.0, 5.0, 6.0]]
    assert abs(sinf - 1 / 3) < 1e-9 and abs(semp - 1 / 3) < 1e-9


def test_graph_pooling_sparse_equals_dense():
    from scipy.sparse import csr_matrix
    rng = np.random.default_rng(3)
    A = (rng.random((30, 30)) < 0.15).astype(float)
    P = cf.row_normalised(A)
    err = rng.integers(0, 2, 30).astype(float)
    err[[2, 7, 11]] = np.nan
    np.testing.assert_allclose(cf._pool(err, P, 0.4, 0.1), cf._pool(err, csr_matrix(P), 0.4, 0.1), rtol=1e-12)
