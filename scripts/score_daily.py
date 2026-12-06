"""Per-day scores of a run, for day-block bootstrap confidence intervals (scripts/bootstrap_ci.py).

Same tuning and conformal methods as score_conformal.py (imported from it), but only one level, a few methods and
horizons, and the test stream cut to targets before --before. Cutting the end of the stream is exact: every
method only uses targets observed before each forecast. Output, per method, horizon and target day (all sensors):
  daily.csv  method, alpha, h, date, n, ae_sum, winkler_sum, cov_sum, width_sum
Sums (not means) so that resampled days pool exactly like the main tables (mean = sum / n over the days).
Usage: python score_daily.py --data DIR --run RUN_DIR --out DIR [--methods raw,qt_node,...] [--horizons 1,4,12]
       [--alpha 0.1] [--before 2020-03-01]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from score_conformal import GAMMA, GRAPH_GRID, QT_GRID, q_at, run_method, winkler_mean  # noqa: E402
from trafficuq import conformal as cf  # noqa: E402
from trafficuq import metrics as mt  # noqa: E402
from trafficuq.data import SPLITS, load_sd, period_bounds  # noqa: E402
from trafficuq.runio import code_version, load_run, write_json  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", default="raw,split_node,aci_node,graph_aci,qt_node")
    p.add_argument("--horizons", default="1,4,12")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--before", default="2020-03-01")
    a = p.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_sd(a.data)
    flow = np.asarray(d.flow, dtype=np.float32)
    P = cf.row_normalised(d.adj)
    run = Path(a.run)
    cfg, pred_t, orig_t, hs = load_run(run, "test")
    _, pred_c, orig_c, _ = load_run(run, "calib")
    _, pred_v, orig_v, _ = load_run(run, "val")
    levels = tuple(cfg["quantiles"])
    methods = a.methods.split(",")
    alpha = a.alpha
    h_sel = [h for h in (int(x) for x in a.horizons.split(",")) if h in hs]
    sp = SPLITS[cfg["split"]]
    ta, tb = period_bounds(d.time, *sp.train)
    with np.errstate(all="ignore"):
        cap = np.nanmax(flow[ta:tb], axis=0)
    cap = np.where(np.isfinite(cap), cap, np.nanmax(flow[ta:tb])).astype(np.float32)
    cut = pd.Timestamp(a.before, tz=d.time.tz)

    rows, tuning, check = [], {}, {}
    for h in h_sel:
        k = hs.index(h)
        keep = np.asarray(d.time[orig_t + h] < cut)
        assert keep[: keep.sum()].all(), "test origins not sorted"
        o = orig_t[: keep.sum()]
        day = d.time[o + h].tz_localize(None).normalize() if d.time.tz else d.time[o + h].normalize()
        day_ids, day_idx = np.unique(np.asarray(day), return_inverse=True)
        y_t, y_c, y_v = flow[o + h], flow[orig_c + h], flow[orig_v + h]
        pt = np.asarray(pred_t[: len(o), k], dtype=np.float32)
        pc, pv = (np.asarray(x[:, k], dtype=np.float32) for x in (pred_c, pred_v))
        lv_lo, lv_hi = alpha / 2, 1 - alpha / 2
        cal = (q_at(pc, levels, lv_lo), q_at(pc, levels, lv_hi), y_c)
        stream = (q_at(pt, levels, lv_lo), q_at(pt, levels, lv_hi), y_t)
        vcal = (q_at(pv, levels, lv_lo), q_at(pv, levels, lv_hi), y_v)
        grid_g, grid_q = {}, {}
        if "graph_aci" in methods:
            for ln, lg in GRAPH_GRID:
                lo, hi, _ = cf.graph_pooled_aci(*vcal, *cal, alpha, P, ln=ln, lg=lg, gamma=GAMMA, delay=h)
                grid_g[f"{ln},{lg}"] = winkler_mean(lo, hi, cal[2], alpha, cap)
        if "qt_node" in methods:
            for lr in QT_GRID:
                lo, hi, _ = cf.quantile_tracker(*vcal, *cal, alpha, lr=lr, delay=h)
                grid_q[str(lr)] = winkler_mean(lo, hi, cal[2], alpha, cap)
        best_g = min(grid_g, key=lambda s: grid_g[s][0]) if grid_g else "0,0"
        best_q = min(grid_q, key=lambda s: grid_q[s][0]) if grid_q else "0.01"
        tuned = {"graph": tuple(float(x) for x in best_g.split(",")), "qt_lr": float(best_q)}
        tuning[f"h{h}_a{alpha}"] = {"graph_best": best_g, "qt_best": best_q}
        med = pt[..., list(np.round(levels, 6)).index(0.5)].astype(np.float64)
        ae = np.abs(y_t - med)                                       # NaN where y missing
        n_day = np.bincount(day_idx, weights=np.sum(~np.isnan(y_t), axis=1), minlength=len(day_ids))
        ae_day = np.bincount(day_idx, weights=np.nansum(ae, axis=1), minlength=len(day_ids))
        for mname in methods:
            tm = time.time()
            lo, hi, _ = run_method(mname, alpha, h, cal, stream, P, tuned)
            lo, hi, _, _ = cf.bound_intervals(lo, hi, cap)
            s = mt.interval_stats(lo, hi, y_t, alpha)
            sums = {kk: np.bincount(day_idx, weights=np.nansum(s[kk], axis=1), minlength=len(day_ids))
                    for kk in ("winkler", "cov", "width")}
            for j, dd in enumerate(day_ids):
                rows.append({"method": mname, "alpha": alpha, "h": h, "date": str(pd.Timestamp(dd).date()),
                             "n": int(n_day[j]), "ae_sum": ae_day[j], "winkler_sum": sums["winkler"][j],
                             "cov_sum": sums["cov"][j], "width_sum": sums["width"][j]})
            check[f"{mname}_h{h}"] = {"ae": float(ae_day.sum() / n_day.sum()),
                                      "winkler": float(sums["winkler"].sum() / n_day.sum()),
                                      "cov": float(sums["cov"].sum() / n_day.sum()), "days": int(len(day_ids))}
            print(f"h{h} {mname}: {time.time() - tm:.1f}s  winkler {check[f'{mname}_h{h}']['winkler']:.2f}",
                  flush=True)

    pd.DataFrame(rows).to_csv(out / "daily.csv", index=False, float_format="%.8g")
    write_json(out / "summary.json", {"run": str(run), "run_config": cfg, "code_commit": code_version(HERE),
                                      "methods": methods, "alpha": alpha, "horizons": h_sel, "before": a.before,
                                      "tuning": tuning, "pooled_check": check,
                                      "total_s": round(time.time() - t0, 1)})
    print("daily scoring done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
