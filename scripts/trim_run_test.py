"""Cut a run's test predictions to forecast origins before a date (smaller re-upload to Kaggle).

Rewrites pred_test.npy / origins_test.npy in place, keeping origins with time < --before, and records the cut in
config.json ("test_trimmed_before"). Validation and calibration parts are untouched.
Usage: python trim_run_test.py --time DATA/time.npy --before 2020-03-01 RUN [RUN ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--time", required=True)
    p.add_argument("--before", default="2020-03-01")
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    t = pd.DatetimeIndex(np.load(a.time, allow_pickle=True))
    cut = int((t < pd.Timestamp(a.before, tz=t.tz)).sum())               # first index at/after the date
    for r in map(Path, a.runs):
        o = np.load(r / "origins_test.npy")
        keep = int((o < cut).sum())
        assert (o[:keep] < cut).all(), "origins not sorted"
        src = np.load(r / "pred_test.npy", mmap_mode="r")
        tmp = r / "pred_test.trim.npy"
        dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=src.dtype, shape=(keep,) + src.shape[1:])
        for c in range(0, keep, a.chunk):
            dst[c:c + a.chunk] = src[c:min(c + a.chunk, keep)]
        dst.flush()
        del dst, src
        tmp.replace(r / "pred_test.npy")
        np.save(r / "origins_test.npy", o[:keep])
        cfg = json.loads((r / "config.json").read_text())
        cfg["test_trimmed_before"] = a.before
        (r / "config.json").write_text(json.dumps(cfg, indent=2))
        print(f"{r.name}: test origins {len(o)} -> {keep}")


if __name__ == "__main__":
    main()
