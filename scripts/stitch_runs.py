"""E3 repair strategy "yearly retrain": assemble one run from several trained runs, by year of issue time.

Each test origin of the base run is predicted by the run listed for the year of its issue time, e.g. for E1:
  2018 <- gwnet_E1_s0, 2019 <- gwnet_R18_s0, 2020 <- gwnet_E2_s0, 2021 <- gwnet_R20_s0.
If that run has no prediction for the origin (origins whose 12 targets cross a year boundary are not in the
next model's test set), the previous year's run is used. Validation and calibration predictions come from
the first run, i.e. what a deployed system starts with. Output in the common run format.

Usage: python stitch_runs.py --out DIR --year 2018=RUN_DIR --year 2019=RUN_DIR ... [--name retrain_gwnet_E1]
The first --year run is the base: its test origins define the output.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from trafficuq.data import load_sd  # noqa: E402
from trafficuq.runio import code_version, load_run, open_pred, write_json  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--year", action="append", required=True, help="YEAR=RUN_DIR, in year order")
    p.add_argument("--chunk", type=int, default=4096)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    segs = [(int(y), Path(r)) for y, r in (s.split("=", 1) for s in a.year)]
    d = load_sd(a.data)
    base_cfg, _, base_orig, hs = load_run(segs[0][1], "test")
    runs = []
    for y, r in segs:
        cfg, pred, orig, h2 = load_run(r, "test")
        assert h2 == hs and list(cfg["quantiles"]) == list(base_cfg["quantiles"]), r
        assert np.all(np.diff(orig) > 0), f"origins not sorted in {r}"
        runs.append((y, r, pred, orig))

    year = d.time[base_orig].year.values
    src = np.full(len(base_orig), -1)
    row = np.full(len(base_orig), -1)
    for k, (y, r, pred, orig) in enumerate(runs):
        sel = year >= y if k else np.ones(len(year), bool)   # first run also covers origins issued before its year
        pos = np.searchsorted(orig, base_orig[sel])
        ok = (pos < len(orig)) & (orig[np.minimum(pos, len(orig) - 1)] == base_orig[sel])
        idx = np.flatnonzero(sel)[ok]
        src[idx], row[idx] = k, pos[ok]                      # later years overwrite; fallback = earlier run
    assert (src >= 0).all(), "some origins have no prediction in any run"

    shp = runs[0][2].shape
    arr = open_pred(out, "test", len(base_orig), shp[1], shp[2], shp[3])
    for k, (_, _, pred, _) in enumerate(runs):
        idx = np.flatnonzero(src == k)
        for c in range(0, len(idx), a.chunk):
            ii = idx[c:c + a.chunk]
            arr[ii] = pred[row[ii]]
    arr.flush()
    del arr
    np.save(out / "origins_test.npy", base_orig)
    for part in ("val", "calib"):
        for f in (f"pred_{part}.npy", f"origins_{part}.npy"):
            if (segs[0][1] / f).exists():
                shutil.copyfile(segs[0][1] / f, out / f)
    usage = pd.Series([segs[k][0] for k in src]).value_counts().sort_index()
    cfg = {**{k: base_cfg[k] for k in ("model", "split", "seed", "quantiles", "save_horizons") if k in base_cfg},
           "strategy": "yearly_retrain", "segments": {str(y): str(r) for y, r in segs},
           "segment_commits": {str(y): json.loads((r / "config.json").read_text()).get("code_commit") for y, r in segs},
           "origins_per_segment": {str(k): int(v) for k, v in usage.items()}, "code_commit": code_version(HERE)}
    write_json(out / "config.json", cfg)
    write_json(out / "summary.json", cfg)
    print("stitched", len(base_orig), "origins:", cfg["origins_per_segment"])


if __name__ == "__main__":
    main()
