"""Common run-folder format shared by all models (neural and CPU baselines).

<run>/config.json                 model, split, seed, settings, code_commit
<run>/summary.json                timings and anything model-specific
<run>/pred_<part>.npy             float16 (n_origins, len(save_horizons), N, Q), quantiles ascending
<run>/origins_<part>.npy          int64 forecast-origin indices into the dataset
config.json must contain "save_horizons" (1-based steps) and "quantiles".
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

SAVE_HORIZONS = (1, 2, 4, 12)


def code_version(here: Path) -> str:
    for p in (here, *here.parents):
        f = p / "GIT_COMMIT"
        if f.exists():
            return f.read_text().strip()
    try:
        return subprocess.check_output(["git", "-C", str(here), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def open_pred(out: Path, part: str, n_origins: int, n_h: int, n_nodes: int, n_q: int):
    return np.lib.format.open_memmap(out / f"pred_{part}.npy", mode="w+", dtype=np.float16,
                                     shape=(n_origins, n_h, n_nodes, n_q))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def load_run(run: Path, part: str):
    cfg = json.loads((run / "config.json").read_text())
    pred = np.load(run / f"pred_{part}.npy", mmap_mode="r")
    orig = np.load(run / f"origins_{part}.npy")
    hs = [int(h) for h in str(cfg.get("save_horizons", "1,2,4,12")).split(",")] \
        if isinstance(cfg.get("save_horizons", "1,2,4,12"), str) else list(cfg["save_horizons"])
    return cfg, pred, orig, hs
