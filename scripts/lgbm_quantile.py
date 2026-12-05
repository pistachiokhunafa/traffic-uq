"""LightGBM-quantile baseline with graph features. One model per (horizon, quantile level).

Rows are (forecast origin t, sensor i) pairs for a horizon h; target flow[t + h, i]. Features (NaN kept;
LightGBM routes missing values):
  lag0..lag11        flow[t-k, i]
  d1                 lag0 - lag1
  nbf0..2, nbb0      adjacency-weighted mean flow of observed downstream (forward transition) neighbours
                     at t, t-1, t-2, and of upstream (backward) neighbours at t
  seas_d1, seas_w1, seas_w2   flow[t+h-96], flow[t+h-672], flow[t+h-1344] (same time yesterday / 1, 2 weeks ago)
  tod, dow, holiday  calendar of the target time
  node (categorical), fwy (categorical), lanes, dir, lat, lng
Training rows: uniform random (origin, sensor) sample from the train period, rows with missing target
dropped, up to --max-train-rows per horizon. Early stopping on a sample of the validation month.
Quantiles are sorted after prediction (crossing rate recorded). Output in the common run format.

Usage: python lgbm_quantile.py --data DIR --split E1 --out DIR [--max-train-rows 4000000] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from trafficuq.data import SPLITS, load_sd, split_origins  # noqa: E402
from trafficuq.losses import QUANTILES  # noqa: E402
from trafficuq.models.gwnet import asym_adj  # noqa: E402
from trafficuq.runio import SAVE_HORIZONS, code_version, open_pred, write_json  # noqa: E402

FEATURES = ([f"lag{k}" for k in range(12)] + ["d1", "nbf0", "nbf1", "nbf2", "nbb0", "seas_d1", "seas_w1",
            "seas_w2", "tod", "dow", "holiday", "node", "fwy", "lanes", "dir", "lat", "lng"])
CATEGORICAL = ["node", "fwy"]


def neighbour_mean(flow: np.ndarray, P: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """(T, N) weighted mean over observed neighbours, NaN if none observed."""
    out = np.empty_like(flow)
    Pt = P.T.astype(np.float32)
    for k in range(0, len(flow), chunk):
        f = flow[k:k + chunk]
        obs = ~np.isnan(f)
        num = np.where(obs, f, 0).astype(np.float32) @ Pt
        den = obs.astype(np.float32) @ Pt
        out[k:k + chunk] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return out


class FeatureBuilder:
    def __init__(self, d):
        self.flow = np.asarray(d.flow, dtype=np.float32)
        A = np.asarray(d.adj, dtype=np.float64).copy()
        np.fill_diagonal(A, 0)
        self.nbf = neighbour_mean(self.flow, asym_adj(A))
        self.nbb = neighbour_mean(self.flow, asym_adj(A.T))
        self.tod = d.cal["tod"].values.astype(np.float32)
        self.dow = d.cal["dow"].values.astype(np.float32)
        self.hol = d.cal["holiday"].values.astype(np.float32)
        m = d.meta
        self.static = np.stack([
            np.arange(len(m), dtype=np.float32),
            pd.factorize(m["Fwy"])[0].astype(np.float32),
            m["Lanes"].values.astype(np.float32),
            pd.factorize(m["Direction"])[0].astype(np.float32),
            m["Lat"].values.astype(np.float32),
            m["Lng"].values.astype(np.float32)], axis=1)                 # (N, 6)
        self.T = len(self.flow)

    def _g(self, arr, t, i):
        ok = (t >= 0) & (t < self.T)
        v = arr[np.clip(t, 0, self.T - 1), i]
        return np.where(ok, v, np.nan)

    def rows(self, t: np.ndarray, i: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
        cols = [self._g(self.flow, t - k, i) for k in range(12)]
        cols.append(cols[0] - cols[1])
        cols += [self._g(self.nbf, t - k, i) for k in range(3)] + [self._g(self.nbb, t, i)]
        s = t + h
        cols += [self._g(self.flow, s - lag, i) for lag in (96, 672, 1344)]
        sc = np.clip(s, 0, self.T - 1)
        cols += [self.tod[sc], self.dow[sc], self.hol[sc]]
        X = np.column_stack(cols + [self.static[i]]).astype(np.float32)
        y = self._g(self.flow, s, i)
        return X, y


def sample(origins: np.ndarray, n_nodes: int, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    k = min(n, len(origins) * n_nodes)
    flat = rng.choice(len(origins) * n_nodes, size=k, replace=False)
    return origins[flat // n_nodes], flat % n_nodes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="E1", choices=list(SPLITS))
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-train-rows", type=int, default=4_000_000)
    p.add_argument("--val-rows", type=int, default=500_000)
    p.add_argument("--rounds", type=int, default=600)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--leaves", type=int, default=127)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--pred-parts", default="val,calib,test")
    p.add_argument("--limit-origins", type=int, default=0, help="keep the first N val/calib/test origins (smoke tests)")
    p.add_argument("--chunk-origins", type=int, default=1000)
    p.add_argument("--horizons", default=",".join(map(str, SAVE_HORIZONS)),
                   help="subset of saved horizons (to split one split over several sessions)")
    p.add_argument("--max-bin", type=int, default=255)
    p.add_argument("--load-models", default=None,
                   help="run folder of an earlier fit (its models/ and config.json): skip training, only predict")
    a = p.parse_args()
    out = Path(a.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    d = load_sd(a.data)
    fb = FeatureBuilder(d)
    orig = split_origins(d.time, SPLITS[a.split])
    if a.limit_origins:
        orig = {k: (v if k == "train" else v[:a.limit_origins]) for k, v in orig.items()}
    feat_s = time.time() - t0
    params = dict(objective="quantile", learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  num_threads=a.threads, seed=a.seed, verbose=-1, max_bin=a.max_bin)
    hz = [int(x) for x in a.horizons.split(",")]
    models, train_log = {}, []
    if a.load_models:                                   # predict-only: same models, same features
        src = Path(a.load_models)
        old = json.loads((src / "config.json").read_text())
        assert old["split"] == a.split and [int(x) for x in str(old["save_horizons"]).split(",")] == hz, \
            "load-models: split / horizons differ from the saved fit"
        for h in hz:
            for q in QUANTILES:
                models[(h, q)] = lgb.Booster(model_file=str(src / "models" / f"h{h}_q{q}.txt"))
        train_log = [{"loaded_from": str(src), "code_commit_of_fit": old.get("code_commit")}]
        params = old.get("params", params)
    else:
        for h in hz:
            tt, ii = sample(orig["train"], d.n_nodes, a.max_train_rows, rng)
            X, y = fb.rows(tt, ii, h)
            keep = ~np.isnan(y)
            X, y = X[keep], y[keep]
            tv, iv = sample(orig["val"], d.n_nodes, a.val_rows, rng)
            Xv, yv = fb.rows(tv, iv, h)
            kv = ~np.isnan(yv)
            dtr = lgb.Dataset(X, y, feature_name=FEATURES, categorical_feature=CATEGORICAL, free_raw_data=False)
            dva = lgb.Dataset(Xv[kv], yv[kv], reference=dtr)
            for q in QUANTILES:
                ts = time.time()
                m = lgb.train({**params, "alpha": q}, dtr, num_boost_round=a.rounds, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(30, verbose=False)])
                m.save_model(str(out / "models" / f"h{h}_q{q}.txt"))  # saved up to the best iteration
                models[(h, q)] = m
                rec = {"h": h, "q": q, "rows": int(len(y)), "best_iter": int(m.best_iteration),
                       "val_pinball": float(m.best_score["valid_0"]["quantile"]), "train_s": round(time.time() - ts, 1)}
                train_log.append(rec)
                print(rec, flush=True)
            del X, y, Xv, yv, dtr, dva
    train_s = time.time() - t0 - feat_s

    pred_s, crossing = {}, {}
    for part in [x for x in a.pred_parts.split(",") if x]:
        ts = time.time()
        idx = orig[part]
        arr = open_pred(out, part, len(idx), len(hz), d.n_nodes, len(QUANTILES))
        np.save(out / f"origins_{part}.npy", idx)
        n_cross = n_tot = 0
        nodes = np.arange(d.n_nodes)
        for k0 in range(0, len(idx), a.chunk_origins):
            oc = idx[k0:k0 + a.chunk_origins]
            tt = np.repeat(oc, d.n_nodes)
            ii = np.tile(nodes, len(oc))
            for k, h in enumerate(hz):
                X, _ = fb.rows(tt, ii, h)
                qs = np.stack([models[(h, q)].predict(X, num_threads=a.threads,
                                                      num_iteration=models[(h, q)].best_iteration or None)
                               for q in QUANTILES], axis=-1)
                n_cross += int((np.diff(qs, axis=-1) < 0).any(-1).sum())
                n_tot += len(qs)
                qs = np.maximum(np.sort(qs, axis=-1), 0)
                arr[k0:k0 + len(oc), k] = qs.reshape(len(oc), d.n_nodes, len(QUANTILES)).astype(np.float16)
        arr.flush()
        del arr
        pred_s[part] = round(time.time() - ts, 1)
        crossing[part] = n_cross / max(n_tot, 1)
        print(part, "predicted in", pred_s[part], "s; crossing share", round(crossing[part], 4), flush=True)

    cfg = {"model": "lgbm_quantile", "split": a.split, "seed": a.seed, "code_commit": code_version(HERE),
           "save_horizons": ",".join(map(str, hz)), "quantiles": QUANTILES, "features": FEATURES,
           "params": params, **{k: v for k, v in vars(a).items() if k not in ("data", "out")}}
    write_json(out / "config.json", cfg)
    write_json(out / "summary.json", {**cfg, "feature_prep_s": round(feat_s, 1), "train_s": round(train_s, 1),
                                      "predict_s": pred_s, "quantile_crossing_share": crossing,
                                      "train_log": train_log, "total_s": round(time.time() - t0, 1)})
    print("lgbm done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
