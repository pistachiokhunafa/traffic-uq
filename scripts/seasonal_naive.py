"""Seasonal-naive quantile baseline: same time last week + empirical residual quantiles.

Point forecast for target time s = t + h: flow[s - 672] (one week = 672 steps), else flow[s - 1344],
else the sensor's training median at that time of day. Quantiles: point + empirical quantiles of the
training residuals flow[s] - flow[s - 672], per sensor and hour of day (24 x N x 7). The forecast does
not depend on the origin, so all horizons use the same residual table. Output in the common run format.

Usage: python seasonal_naive.py --data DIR --split E1 --out DIR
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from trafficuq.data import SPLITS, load_sd, period_bounds, split_origins  # noqa: E402
from trafficuq.losses import QUANTILES  # noqa: E402
from trafficuq.runio import SAVE_HORIZONS, code_version, open_pred, write_json  # noqa: E402

WEEK = 672


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="E1", choices=list(SPLITS))
    p.add_argument("--out", required=True)
    p.add_argument("--pred-parts", default="val,calib,test")
    p.add_argument("--limit-origins", type=int, default=0, help="keep the first N val/calib/test origins (smoke tests)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = load_sd(a.data)
    flow = np.asarray(d.flow, dtype=np.float32)
    tod = d.cal["tod"].values
    hour = tod // 4
    sp = SPLITS[a.split]
    ta, tb = period_bounds(d.time, *sp.train)
    lo_r = max(ta, WEEK)
    resid = flow[lo_r:tb] - flow[lo_r - WEEK:tb - WEEK]
    rq = np.full((24, d.n_nodes, len(QUANTILES)), np.nan, dtype=np.float32)
    for hr in range(24):
        rows = hour[lo_r:tb] == hr
        rq[hr] = np.nanquantile(resid[rows], QUANTILES, axis=0).T
    rq = np.where(np.isnan(rq), 0.0, rq)                         # sensors with no residuals: zero spread
    med = np.full((96, d.n_nodes), np.nan, dtype=np.float32)
    for k in range(96):
        med[k] = np.nanmedian(flow[ta:tb][tod[ta:tb] == k], axis=0)
    med = np.nan_to_num(med, nan=float(np.nanmedian(flow[ta:tb])))
    fit_s = time.time() - t0

    orig = split_origins(d.time, sp)
    if a.limit_origins:
        orig = {k: (v if k == "train" else v[:a.limit_origins]) for k, v in orig.items()}
    fallback = {}
    for part in [x for x in a.pred_parts.split(",") if x]:
        idx = orig[part]
        arr = open_pred(out, part, len(idx), len(SAVE_HORIZONS), d.n_nodes, len(QUANTILES))
        np.save(out / f"origins_{part}.npy", idx)
        nfb = 0
        for k, h in enumerate(SAVE_HORIZONS):
            s = idx + h
            pt = flow[s - WEEK]
            miss = np.isnan(pt)
            pt = np.where(miss, flow[np.maximum(s - 2 * WEEK, 0)], pt)
            miss2 = np.isnan(pt)
            pt = np.where(miss2, med[tod[s]], pt)
            nfb += int(miss2.sum())
            q = pt[..., None] + rq[hour[s]]
            arr[:, k] = np.maximum(q, 0).astype(np.float16)
        arr.flush()
        del arr
        fallback[part] = nfb
    cfg = {"model": "seasonal_naive", "split": a.split, "seed": 0, "code_commit": code_version(HERE),
           "save_horizons": ",".join(map(str, SAVE_HORIZONS)), "quantiles": QUANTILES,
           "residual_table": "per sensor x hour of day, training residuals vs one week earlier"}
    write_json(out / "config.json", cfg)
    write_json(out / "summary.json", {**cfg, "fit_s": round(fit_s, 1), "total_s": round(time.time() - t0, 1),
                                      "median_fallbacks": fallback})
    print("seasonal naive done", a.split, round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
