"""Apply conformal methods to a run's quantile forecasts and score everything on the test period.

For each saved horizon h and nominal level (80%, 90%):
  raw          the model's own central quantile interval (uncalibrated)
  split_global split CQR, one correction per horizon          (calibration month)
  split_node   split CQR, one correction per sensor and horizon
  aci_global   ACI, one alpha per horizon, delayed feedback (delay = h steps)
  aci_node     ACI per sensor, delayed feedback
  aci_node_immediate   ACI per sensor with delay 1 (the usual, optimistic assumption)
  dtaci_node   per-sensor DtACI (dynamic learning rate; CONTINA-style baseline, our approximation)
  qt_node      conformal quantile tracking (P-control) per sensor, delayed
  graph_aci    graph-pooled delay-aware ACI (our hypothesis), pooling weights tuned on validation
Intervals are clipped to [0, training maximum of the sensor] before scoring (and before tuning), so an
infinite ACI interval counts as the whole plausible range and an empty one as zero width; the shares of
infinite and empty intervals are recorded in summary.json. Months/years refer to the target time.
Tuning (graph pooling weights, QT step) uses only the validation month (scores) and calibration month
(stream); the test period is never used for tuning. ACI gamma = 0.005 (Gibbs & Candès 2021).

Outputs in --out (small files, git-friendly):
  monthly.csv   method, alpha, h, month, panel(all|stable), n, ae, rmse, crps, cov, width, winkler
  hourly.csv    method, alpha, h, hour of target, cov, width, n (all sensors, whole test period)
  node_year.csv.gz   method, alpha, h, year, node, cov, width, n
  dispersion.csv     method, alpha, h, year: share of sensors > 5 pp under target, quartiles of sensor coverage
  tuning.json, summary.json
Usage: python score_conformal.py --data DIR --run RUN_DIR --out DIR [--methods ...] [--alphas 0.2,0.1]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from trafficuq import conformal as cf  # noqa: E402
from trafficuq import metrics as mt  # noqa: E402
from trafficuq.data import SPLITS, load_sd, period_bounds  # noqa: E402
from trafficuq.runio import code_version, load_run, write_json  # noqa: E402

ALL_METHODS = ["raw", "split_global", "split_node", "aci_global", "aci_node", "aci_node_immediate",
               "dtaci_node", "qt_node", "graph_aci"]
GAMMA = 0.005
GRAPH_GRID = [(ln, lg) for ln in (0.0, 0.25, 0.5, 0.75) for lg in (0.0, 0.1, 0.25) if ln + lg < 1]
QT_GRID = (0.005, 0.01, 0.02, 0.05, 0.1)


def q_at(pred, levels, lv):
    return pred[..., list(np.round(levels, 6)).index(round(lv, 6))].astype(np.float32)


def run_method(name, alpha, h, cal, stream, P, tuned):
    (qlo_c, qhi_c, y_c), (qlo, qhi, y) = cal, stream
    if name == "raw":
        return qlo, qhi, {}
    if name == "split_global":
        return cf.split_cqr(qlo_c, qhi_c, y_c, qlo, qhi, alpha, scope="global")
    if name == "split_node":
        return cf.split_cqr(qlo_c, qhi_c, y_c, qlo, qhi, alpha, scope="node")
    if name == "aci_global":
        return cf.aci(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha, gamma=GAMMA, delay=h, scope="global")
    if name == "aci_node":
        return cf.aci(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha, gamma=GAMMA, delay=h)
    if name == "aci_node_immediate":
        return cf.aci(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha, gamma=GAMMA, delay=1)
    if name == "dtaci_node":
        return cf.dtaci(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha, delay=h)
    if name == "qt_node":
        return cf.quantile_tracker(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha, lr=tuned["qt_lr"], delay=h)
    if name == "graph_aci":
        ln, lg = tuned["graph"]
        return cf.graph_pooled_aci(qlo_c, qhi_c, y_c, qlo, qhi, y, alpha, P, ln=ln, lg=lg, gamma=GAMMA, delay=h)
    raise ValueError(name)


def winkler_mean(lo, hi, y, alpha, cap):
    lo, hi, _, _ = cf.bound_intervals(lo, hi, cap)
    s = mt.interval_stats(lo, hi, y, alpha)
    return float(np.nanmean(s["winkler"])), float(np.nanmean(s["cov"]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", default=",".join(ALL_METHODS))
    p.add_argument("--alphas", default="0.2,0.1")
    p.add_argument("--horizons", default="", help="subset of saved horizons, e.g. 1,4")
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
    alphas = [float(x) for x in a.alphas.split(",")]
    h_sel = [int(x) for x in a.horizons.split(",")] if a.horizons else hs
    sp = SPLITS[cfg["split"]]
    ta, tb = period_bounds(d.time, *sp.train)
    with np.errstate(all="ignore"):
        cap = np.nanmax(flow[ta:tb], axis=0)
    cap = np.where(np.isfinite(cap), cap, np.nanmax(flow[ta:tb])).astype(np.float32)

    rows_m, rows_h, rows_n, tuning, diag = [], [], [], {}, {}
    for h in h_sel:
        k = hs.index(h)
        times = d.time[orig_t + h]                                   # target time
        month = times.to_period("M").astype(str).values
        year = times.year.values
        month_ids = pd.unique(month)
        y_t = flow[orig_t + h]
        y_c = flow[orig_c + h]
        y_v = flow[orig_v + h]
        tgt_hour = d.cal["tod"].values[orig_t + h] // 4
        pt, pc, pv = (np.asarray(x[:, k], dtype=np.float32) for x in (pred_t, pred_c, pred_v))
        for alpha in alphas:
            lv_lo, lv_hi = alpha / 2, 1 - alpha / 2
            cal = (q_at(pc, levels, lv_lo), q_at(pc, levels, lv_hi), y_c)
            stream = (q_at(pt, levels, lv_lo), q_at(pt, levels, lv_hi), y_t)
            # --- tuning on validation scores -> calibration-month stream
            tv = time.time()
            vcal = (q_at(pv, levels, lv_lo), q_at(pv, levels, lv_hi), y_v)
            vstream = cal
            grid_g = {}
            if "graph_aci" in methods:
                for ln, lg in GRAPH_GRID:
                    lo, hi, _ = cf.graph_pooled_aci(*vcal, *vstream, alpha, P, ln=ln, lg=lg, gamma=GAMMA, delay=h)
                    grid_g[f"{ln},{lg}"] = winkler_mean(lo, hi, vstream[2], alpha, cap)
            grid_q = {}
            if "qt_node" in methods:
                for lr in QT_GRID:
                    lo, hi, _ = cf.quantile_tracker(*vcal, *vstream, alpha, lr=lr, delay=h)
                    grid_q[str(lr)] = winkler_mean(lo, hi, vstream[2], alpha, cap)
            best_g = min(grid_g, key=lambda s: grid_g[s][0]) if grid_g else "0,0"
            best_q = min(grid_q, key=lambda s: grid_q[s][0]) if grid_q else "0.01"
            tuned = {"graph": tuple(float(x) for x in best_g.split(",")), "qt_lr": float(best_q)}
            tuning[f"h{h}_a{alpha}"] = {"graph_grid": grid_g, "graph_best": best_g, "qt_grid": grid_q,
                                        "qt_best": best_q, "seconds": round(time.time() - tv, 1)}
            for mname in methods:
                tm = time.time()
                lo, hi, info = run_method(mname, alpha, h, cal, stream, P, tuned)
                lo, hi, sh_inf, sh_empty = cf.bound_intervals(lo, hi, cap)
                diag[f"{mname}_h{h}_a{alpha}"] = {"seconds": round(time.time() - tm, 1), "share_infinite": sh_inf,
                                                  "share_empty": sh_empty,
                                                  **{kk: vv for kk, vv in info.items()
                                                     if np.ndim(vv) == 0 and kk != "share_infinite"}}
                for mo in month_ids:
                    sel = month == mo
                    el = mt.elementwise(pt[sel], y_t[sel], levels, intervals=(alpha,),
                                        bounds={alpha: (lo[sel], hi[sel])})
                    kk = int(round((1 - alpha) * 100))
                    for panel, cols in (("all", slice(None)), ("stable", d.panel)):
                        r = mt.finalize(mt.reduce({x: v[:, cols] for x, v in el.items()}))
                        rows_m.append({"method": mname, "alpha": alpha, "h": h, "month": mo, "panel": panel,
                                       "n": int(r["n"]), "ae": r["ae"], "rmse": r["rmse"], "crps": r["crps"],
                                       "cov": r[f"cov{kk}"], "width": r[f"width{kk}"], "winkler": r[f"winkler{kk}"]})
                s = mt.interval_stats(lo, hi, y_t, alpha)
                for hr in range(24):
                    sel = tgt_hour == hr
                    rows_h.append({"method": mname, "alpha": alpha, "h": h, "hour": hr,
                                   "cov": float(np.nanmean(s["cov"][sel])), "width": float(np.nanmean(s["width"][sel])),
                                   "n": int(np.sum(~np.isnan(s["cov"][sel])))})
                for yr in np.unique(year):
                    sel = year == yr
                    with np.errstate(invalid="ignore"):
                        cov_n = np.nanmean(s["cov"][sel], axis=0)
                        wid_n = np.nanmean(s["width"][sel], axis=0)
                    n_n = np.sum(~np.isnan(s["cov"][sel]), axis=0)
                    for j in range(d.n_nodes):
                        rows_n.append((mname, alpha, h, int(yr), j, cov_n[j], wid_n[j], int(n_n[j])))
                print(f"h{h} a{alpha} {mname}: {time.time() - tm:.1f}s", flush=True)

    mdf = pd.DataFrame(rows_m)
    mdf.to_csv(out / "monthly.csv", index=False, float_format="%.5g")
    pd.DataFrame(rows_h).to_csv(out / "hourly.csv", index=False, float_format="%.5g")
    ndf = pd.DataFrame(rows_n, columns=["method", "alpha", "h", "year", "node", "cov", "width", "n"])
    ndf.to_csv(out / "node_year.csv.gz", index=False, float_format="%.5g")
    disp = []
    for (mname, alpha, h, yr), g in ndf[ndf.n >= 500].groupby(["method", "alpha", "h", "year"]):
        target = 1 - alpha
        c = g["cov"].values
        disp.append({"method": mname, "alpha": alpha, "h": h, "year": yr, "nodes": len(c),
                     "share_under_5pp": float(np.mean(c < target - 0.05)),
                     "q10": float(np.quantile(c, 0.1)), "q25": float(np.quantile(c, 0.25)),
                     "median": float(np.median(c)), "q75": float(np.quantile(c, 0.75)), "min": float(c.min())})
    pd.DataFrame(disp).to_csv(out / "dispersion.csv", index=False, float_format="%.5g")
    write_json(out / "tuning.json", tuning)
    write_json(out / "summary.json", {"run": str(run), "run_config": cfg, "code_commit": code_version(HERE),
                                      "methods": methods, "alphas": alphas, "horizons": h_sel, "gamma": GAMMA,
                                      "interval_cap": "per-sensor training maximum; lower bound 0",
                                      "diagnostics": diag, "total_s": round(time.time() - t0, 1)})
    print("scoring done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
