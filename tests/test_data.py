import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trafficuq.aggregate import to_15min  # noqa: E402
from trafficuq.data import SPLITS, Scaler, origins, period_bounds, split_origins, windows  # noqa: E402

import os
PROCESSED = Path(os.environ.get("TRAFFICUQ_DATA", Path(__file__).resolve().parents[1] / "data" / "processed" / "sd"))


def test_to_15min_matches_pandas_resample():
    rng = np.random.default_rng(0)
    t5 = pd.date_range("2019-01-01", periods=3 * 200, freq="5min")
    x = rng.integers(0, 600, size=(len(t5), 7)).astype(np.float32)
    x[rng.random(x.shape) < 0.3] = np.nan
    x[30:33, :] = np.nan                      # a fully missing bin
    ref = pd.DataFrame(x.astype(np.float64), index=t5).resample("15min").mean().round(0)
    got, n = to_15min(x)
    np.testing.assert_array_equal(np.isnan(got), ref.isna().values)
    np.testing.assert_array_equal(np.nan_to_num(got), np.nan_to_num(ref.values))
    assert n[10].max() == 0 and n.max() <= 3


def test_to_15min_rejects_ragged_length():
    with pytest.raises(ValueError):
        to_15min(np.zeros((4, 2), dtype=np.float32))


def _time(days=40, start="2017-01-01"):
    return pd.date_range(start, periods=96 * days, freq="15min")


def test_origins_targets_stay_inside_period():
    t = _time()
    idx = origins(t, "2017-01-10", "2017-01-20")
    a, b = period_bounds(t, "2017-01-10", "2017-01-20")
    assert (idx + 1).min() == a                 # first target is the first step of the period
    assert (idx + 12).max() == b - 1            # last target is the last step of the period
    assert len(idx) == (b - a) - 12 + 1


def test_train_origins_keep_inputs_inside():
    t = _time()
    idx = origins(t, "2017-01-01", "2017-01-05", inputs_inside=True)
    a, _ = period_bounds(t, "2017-01-01", "2017-01-05")
    assert (idx - 11).min() == a


def test_windows_shapes_and_alignment():
    flow = np.arange(100 * 3, dtype=np.float32).reshape(100, 3)
    x, y = windows(flow, np.array([20, 50]))
    assert x.shape == (2, 12, 3) and y.shape == (2, 12, 3)
    assert x[0, -1, 0] == flow[20, 0] and y[0, 0, 0] == flow[21, 0]


def test_scaler_ignores_nan():
    f = np.array([[1, np.nan], [3, 5]], dtype=np.float32)
    s = Scaler.fit(f, 0, 2)
    assert s.mean == pytest.approx(3.0) and s.std == pytest.approx(np.std([1, 3, 5]))


@pytest.mark.parametrize("name", list(SPLITS))
def test_splits_are_ordered_and_targets_disjoint(name):
    t = pd.date_range("2017-01-01", "2021-12-31 23:45", freq="15min")
    o = split_origins(t, SPLITS[name])
    order = ["train", "val", "calib", "test"]
    for p, q in zip(order, order[1:]):
        assert (o[p] + 12).max() < (o[q] + 1).min(), f"{name}: {p} targets overlap {q}"


@pytest.mark.skipif(not (PROCESSED / "flow.npy").exists(), reason="processed data not built")
def test_processed_dataset_consistency():
    from trafficuq.data import load_sd
    d = load_sd(PROCESSED)
    assert d.flow.shape == (175296, 716) and d.flow.dtype == np.float32
    assert len(d.time) == len(d.cal) == d.flow.shape[0]
    assert d.adj.shape == (716, 716) and d.panel.sum() == 633
    assert d.info["checks"]["largest_2019_exact_match"]
    # n_obs == 0 exactly where flow is NaN (checked on one year)
    a, b = period_bounds(d.time, "2020-01-01", "2020-12-31")
    np.testing.assert_array_equal(np.isnan(d.flow[a:b]), d.n_obs[a:b] == 0)


def test_finetune_month_plan_no_leakage():
    """Fine-tune origins for month m have all 12 targets in month m-1, before the first origin of month m."""
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from finetune_nn import month_plan
    from trafficuq.data import load_sd
    if not PROCESSED.exists():
        pytest.skip("processed data not available")
    d = load_sd(PROCESSED)
    test = split_origins(d.time, SPLITS["E1"])["test"]
    plan = month_plan(d.time, test, SPLITS["E1"].test[0], len(d.time))
    assert sum(x[2] is not None for x in plan) == 47
    assert sum(len(x[1]) for x in plan) == len(test)
    for month, pred, ft in plan:
        if ft is None:
            continue
        first = pred.min()
        assert (ft + 12 < first).all()
        prev = pd.Period(month) - 1
        assert (d.time[ft + 1].to_period("M") == prev).all() and (d.time[ft + 12].to_period("M") == prev).all()
