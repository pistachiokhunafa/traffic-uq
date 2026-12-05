"""Combine two forecasters by quantile averaging, with one weight per horizon tuned on the validation month.

q_comb = w_h * q_A + (1 - w_h) * q_B, level by level (Vincentization; stays monotone). w_h is chosen on the
validation part from a grid by mean pinball loss (all sensors, observed targets), so the calibration month and
the test period are untouched by tuning. The result is a run in the common format, scored like any other run
by score_conformal.py (which then tunes and applies the conformal methods on validation / calibration).

A model may be given as several run folders that hold different horizons (LightGBM runs split by horizon):
--a DIR[,DIR...] --b DIR[,DIR...]. Only horizons and origins present in both models are kept.

Usage: python combine_runs.py --data DIR --a RUN[,RUN] --b RUN[,RUN] --out DIR [--name gwnet+lgbm]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from trafficuq.data import load_sd  # noqa: E402
from trafficuq.runio import code_version, load_run, open_pred, write_json  # noqa: E402

GRID = np.round(np.arange(0, 1.0001, 0.1), 2)


class Model:
    """One forecaster made of one or more run folders; prediction for (part, horizon, origins)."""

    def __init__(self, dirs: str):
        self.dirs = [Path(x) for x in dirs.split(",")]
        self.cfg = json.loads((self.dirs[0] / "config.json").read_text())
        self.by_h = {}
        for r in self.dirs:
            cfg = json.loads((r / "config.json").read_text())
            hs = [int(h) for h in str(cfg.get("save_horizons", "1,2,4,12")).split(",")]
            for k, h in enumerate(hs):
                self.by_h.setdefault(h, (r, k))

    def origins(self, part: str, h: int) -> np.ndarray:
        r, _ = self.by_h[h]
        return np.load(r / f"origins_{part}.npy")

    def pred(self, part: str, h: int, rows: np.ndarray) -> np.ndarray:
        r, k = self.by_h[h]
        _, p, _, _ = load_run(r, part)
        return np.asarray(p[rows, k], dtype=np.float32)                    # (n, N, Q)


def pinball(q: np.ndarray, y: np.ndarray, levels) -> float:
    lv = np.asarray(levels, np.float32)
    d = y[..., None] - q
    l = np.maximum(lv * d, (lv - 1) * d)
    m = ~np.isnan(y)
    return float(l[m].mean())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--chunk", type=int, default=2048)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    A, B = Model(a.a), Model(a.b)
    assert list(A.cfg["quantiles"]) == list(B.cfg["quantiles"]) and A.cfg["split"] == B.cfg["split"]
    levels = A.cfg["quantiles"]
    hs = sorted(set(A.by_h) & set(B.by_h))
    d = load_sd(a.data)
    flow = d.flow

    orig = {}
    for part in ("val", "calib", "test"):
        o = None
        for h in hs:
            for M in (A, B):
                oo = M.origins(part, h)
                o = oo if o is None else np.intersect1d(o, oo)
        orig[part] = o

    weights, tune = {}, {}
    ov = orig["val"]
    for h in hs:
        ia = np.searchsorted(A.origins("val", h), ov)
        ib = np.searchsorted(B.origins("val", h), ov)
        qa, qb = A.pred("val", h, ia), B.pred("val", h, ib)
        y = np.asarray(flow[ov + h], dtype=np.float32)
        scores = {float(w): pinball(w * qa + (1 - w) * qb, y, levels) for w in GRID}
        weights[h] = min(scores, key=scores.get)
        tune[str(h)] = {"grid_pinball": {f"{k:.1f}": round(v, 4) for k, v in scores.items()}, "best_w_a": weights[h]}
        print(f"h{h}: w_a = {weights[h]:.1f} (val pinball {scores[weights[h]]:.3f}; A alone {scores[1.0]:.3f}, "
              f"B alone {scores[0.0]:.3f})", flush=True)

    for part in ("val", "calib", "test"):
        o = orig[part]
        arr = open_pred(out, part, len(o), len(hs), d.n_nodes, len(levels))
        for k, h in enumerate(hs):
            oa, ob = A.origins(part, h), B.origins(part, h)
            for c in range(0, len(o), a.chunk):
                oc = o[c:c + a.chunk]
                qa = A.pred(part, h, np.searchsorted(oa, oc))
                qb = B.pred(part, h, np.searchsorted(ob, oc))
                arr[c:c + len(oc), k] = (weights[h] * qa + (1 - weights[h]) * qb).astype(np.float16)
        arr.flush()
        del arr
        np.save(out / f"origins_{part}.npy", o)

    name = a.name or f"{A.cfg['model']}+{B.cfg['model']}"
    cfg = {"model": name, "split": A.cfg["split"], "seed": A.cfg.get("seed", 0), "quantiles": levels,
           "save_horizons": ",".join(map(str, hs)), "strategy": "none", "combination": "quantile_average",
           "inputs": "combined", "a": [str(x) for x in A.dirs], "b": [str(x) for x in B.dirs],
           "weights_a_by_h": {str(h): weights[h] for h in hs}, "tuning": tune, "code_commit": code_version(HERE)}
    write_json(out / "config.json", cfg)
    write_json(out / "summary.json", cfg)
    print("combined", {k: len(v) for k, v in orig.items()}, "origins; weights", cfg["weights_a_by_h"])


if __name__ == "__main__":
    main()
