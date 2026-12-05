"""Cross-check the seasonal model inputs (train_nn.py --inputs seasonal) on the real data.

Independent re-computation by timestamp (pandas), not by index arithmetic, for a sample of origins
(random + edge cases: first weeks of 2017, holidays, DST change days, year ends), compared channel by channel
with what Batcher feeds the model. Also reports:
  - whether the time index is a regular 15-min grid (index arithmetic -96 / -672 = exactly 1 day / 1 week),
  - the holidays flagged per year,
  - share of missing values per channel group,
  - how informative each input is: MAE of using it directly as the forecast, per horizon (E1 test, no COVID).
Output: <out>/feature_check.json, printed summary. Exit code 1 if any mismatch.

Usage: python check_seasonal_inputs.py --data DIR --out DIR [--n-random 300]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pandas.tseries.holiday import USFederalHolidayCalendar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from train_nn import SEAS_J, SEASONAL_CHANNELS, Batcher  # noqa: E402
from trafficuq.data import SPLITS, Scaler, load_sd, period_bounds, split_origins  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-random", type=int, default=300)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_sd(a.data, mmap=False)
    T = len(d.time)
    rep = {}

    dt = np.diff(d.time.values).astype("timedelta64[m]").astype(int)
    rep["time_index"] = {"start": str(d.time[0]), "end": str(d.time[-1]), "steps": T, "tz": str(d.time.tz),
                         "regular_15min": bool((dt == 15).all()), "step_minutes_seen": sorted(set(dt.tolist()))}
    fed = USFederalHolidayCalendar().holidays(start="2017-01-01", end="2021-12-31")
    extra = []                                                            # written out independently of data.py
    for y in range(2016, 2022):
        th = [dd for dd in pd.date_range(f"{y}-11-22", f"{y}-11-28") if dd.day_of_week == 3][0]
        extra += [th + pd.Timedelta(days=1), pd.Timestamp(f"{y}-12-24"), pd.Timestamp(f"{y}-12-31")]
    hol = pd.DatetimeIndex(sorted(set(fed) | set(extra)))
    rep["holidays"] = {str(y): [str(x.date()) for x in hol if x.year == y] for y in range(2017, 2022)}

    split = SPLITS["E1"]
    sc = Scaler.fit(d.flow, *period_bounds(d.time, *split.train))
    b = Batcher(d, sc, torch.device("cpu"), "seasonal")

    rng = np.random.default_rng(0)
    pos = {ts: i for i, ts in enumerate(d.time)}                       # timestamp -> index
    edge_days = ["2017-01-01", "2017-01-03", "2017-01-08", "2017-01-09", "2017-11-23", "2017-12-25",
                 "2018-03-11", "2018-11-04", "2018-11-22", "2018-11-23", "2018-12-31", "2019-01-01",
                 "2019-07-04", "2019-07-05", "2020-01-01", "2020-02-29", "2021-12-31"]
    edge = []
    for day in edge_days:
        s = pos.get(pd.Timestamp(day))
        if s is not None:
            edge += [s, s + 32, s + 68, s + 95]                         # 00:00, 08:00, 17:00, 23:45
    idx = np.unique(np.concatenate([rng.integers(11, T - 12, a.n_random), np.array(edge)]))
    idx = idx[(idx >= 11) & (idx < T - 12)]
    x, _ = b(torch.as_tensor(idx))
    x = x.numpy()

    def zval(ts):
        """scaled flow at a timestamp, and missing flag; (0, 1) if before the data start."""
        i = pos.get(ts)
        if i is None:
            return np.zeros(d.n_nodes, np.float32), np.ones(d.n_nodes, np.float32)
        v = d.flow[i].astype(np.float32)
        m = np.isnan(v)
        return np.where(m, 0.0, (v - sc.mean) / sc.std).astype(np.float32), m.astype(np.float32)

    hol_days = set(hol.date)
    q15 = pd.Timedelta(minutes=15)
    diff = {c: 0.0 for c in SEASONAL_CHANNELS}
    for r, t in enumerate(idx):
        t0 = d.time[t]
        for k in range(1, 13):
            tgt = t0 + k * q15                                          # forecast step t+k
            exp = {}
            exp["flow"], exp["miss_flow"] = zval(t0 - (12 - k) * q15)  # slot k <- input step t-12+k
            exp["tod"] = np.full(d.n_nodes, ((t0 - (12 - k) * q15).hour * 4 + (t0 - (12 - k) * q15).minute // 15) / 96)
            exp["dow"] = np.full(d.n_nodes, (t0 - (12 - k) * q15).dayofweek / 7)
            for name, lag in (("yday", pd.Timedelta(days=1)), ("week", pd.Timedelta(days=7))):
                for j in SEAS_J:
                    v, m = zval(tgt - lag + j * q15)
                    exp[f"{name}_{j:+d}"] = v
                    if j == 0:
                        exp[f"miss_{name}"] = m
            exp["hol_target"] = np.full(d.n_nodes, float(tgt.date() in hol_days))
            exp["hol_yday"] = np.full(d.n_nodes, float((tgt - pd.Timedelta(days=1)).date() in hol_days))
            exp["hol_week"] = np.full(d.n_nodes, float((tgt - pd.Timedelta(days=7)).date() in hol_days))
            for c, name in enumerate(SEASONAL_CHANNELS):
                diff[name] = max(diff[name], float(np.abs(x[r, c, :, k - 1] - exp[name]).max()))
    rep["checked_origins"] = int(len(idx))
    rep["max_abs_diff_per_channel"] = {k: round(v, 6) for k, v in diff.items()}
    ok = all(v < 1e-3 for v in diff.values())
    rep["all_match"] = ok

    # informativeness on E1 test, no COVID (targets before 2020-03), sample of origins
    te = split_origins(d.time, split)["test"]
    te = te[d.time[te + 12] < pd.Timestamp("2020-03-01")]
    te = np.sort(rng.choice(te, size=min(3000, len(te)), replace=False))
    xs, ys = b(torch.as_tensor(te))
    xs, ys = xs.numpy(), ys.numpy()                                       # ys (B, 12, N) raw flow
    inv = lambda z: z * sc.std + sc.mean
    rows = {}
    for name in ("flow_last", "yday_+0", "week_+0", "yday_mean5", "week_mean5"):
        if name == "flow_last":
            pred = np.repeat(inv(xs[:, 0, :, -1])[:, None, :], 12, axis=1)       # last observed value
            miss = np.repeat(xs[:, 13, :, -1][:, None, :], 12, axis=1)
        else:
            base = name.split("_")[0]
            c0 = SEASONAL_CHANNELS.index(f"{base}_+0")
            cs = [SEASONAL_CHANNELS.index(f"{base}_{j:+d}") for j in SEAS_J] if "mean5" in name else [c0]
            pred = inv(xs[:, cs].mean(1)).transpose(0, 2, 1)                     # (B, 12, N)
            miss = xs[:, SEASONAL_CHANNELS.index(f"miss_{base}")].transpose(0, 2, 1)
        m = ~np.isnan(ys) & (miss == 0)
        err = np.abs(pred - np.nan_to_num(ys))
        rows[name] = [round(float(err[:, h][m[:, h]].mean()), 2) for h in range(12)]
    rep["naive_mae_by_horizon_E1_test_noCOVID"] = rows
    rep["missing_share"] = {g: round(float(xs[:, SEASONAL_CHANNELS.index(g)].mean()), 4)
                            for g in ("miss_flow", "miss_yday", "miss_week")}
    rep["holiday_share_target"] = round(float(xs[:, SEASONAL_CHANNELS.index("hol_target")].mean()), 4)
    (out / "feature_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    sys.exit(0 if ok and rep["time_index"]["regular_15min"] else 1)


if __name__ == "__main__":
    main()
