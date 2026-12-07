"""Day-block bootstrap confidence intervals for paired differences between models / calibration methods.

Input: folders holding score_daily.py outputs (<dir>/<run>/daily.csv + summary.json), found recursively.
Per model, method and horizon the daily sums are averaged over seeds (same targets in every seed), so a day's
value is the seed-averaged metric. A resample draws whole test days with replacement; a statistic is the pooled
mean over the drawn days (sum / n, as in the main tables). Each comparison is paired: both sides use the same
drawn days in every resample. Reported: observed difference A - B (negative = A better), its 95% percentile
interval, and "significant" only when the interval excludes 0.

Usage: python bootstrap_ci.py --in DIR [DIR ...] --out results/tables/bootstrap_ci.csv [--n 1000] [--seed 0]
       [--block day|week]   (week: resample whole Monday-Sunday weeks, ~113 blocks)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["gwnet", "stid", "gwnet_seas", "stid_seas", "lgbm_quantile", "gwnet_seas+lgbm", "stid_seas+lgbm",
          "gwnet_seas+stid_seas+lgbm", "seasonal_naive", "stid_seas@ft", "gwnet_seas@ft"]


STRATEGY_TAG = {"monthly_finetune": "@ft", "yearly_retrain": "@yr"}


def label(cfg: dict) -> str:
    """model name; '_seas' for seasonal inputs; '@ft' / '@yr' for updated runs (never pooled with the base model)"""
    m = cfg["model"]
    m = f"{m}_seas" if cfg.get("inputs") == "seasonal" else m
    return m + STRATEGY_TAG.get(cfg.get("strategy", "none"), "")


def load(dirs: list[str]) -> pd.DataFrame:
    parts = []
    for root in dirs:
        for f in Path(root).rglob("daily.csv*"):
            s = json.loads((f.parent / "summary.json").read_text())
            df = pd.read_csv(f)
            df["model"], df["seed"] = label(s["run_config"]), s["run_config"].get("seed", 0)
            parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    s0 = df[df.seed == 0].copy()                                      # "<model>#s0": seed 0 alone, for pairing
    s0["model"] = s0.model + "#s0"                                    # an updated seed-0 run with its own base
    df = pd.concat([df, s0], ignore_index=True)
    # seed average of the daily sums (n is the same in every seed: identical targets)
    g = df.groupby(["model", "method", "h", "date"], as_index=False)[
        ["n", "ae_sum", "winkler_sum", "cov_sum", "width_sum"]].mean()
    g["n_seeds"] = df.groupby(["model", "method", "h", "date"]).seed.nunique().values
    return g


def comparisons(models: set[str]) -> list[tuple]:
    """(group, (model_a, method_a), (model_b, method_b), metric, h)"""
    c = []
    for m in [x for x in MODELS if x in models]:
        for h in (1, 4, 12):
            c.append(("quantile tracking vs uncalibrated", (m, "qt_node"), (m, "raw"), "winkler", h))
    for m in [x for x in MODELS if x in models]:
        c.append(("graph-pooled ACI vs per-sensor ACI", (m, "graph_aci"), (m, "aci_node"), "winkler", 12))
    for a, b in (("stid_seas", "gwnet_seas"), ("gwnet_seas+lgbm", "gwnet_seas"), ("gwnet_seas", "lgbm_quantile"),
                 ("stid_seas+lgbm", "stid_seas"), ("stid_seas+lgbm", "gwnet_seas+lgbm"),
                 ("gwnet_seas+stid_seas+lgbm", "gwnet_seas+lgbm"), ("gwnet_seas+stid_seas+lgbm", "stid_seas+lgbm")):
        if a in models and b in models:
            c.append(("model vs model", (a, "raw"), (b, "raw"), "ae", 12))
            c.append(("model vs model", (a, "qt_node"), (b, "qt_node"), "winkler", 12))
            c.append(("model vs model", (a, "raw"), (b, "raw"), "winkler", 12))
    for upd in ("stid_seas@ft", "gwnet_seas@ft"):                      # update vs the same seed never updated
        base = upd.split("@")[0] + "#s0"
        if upd in models and base in models:
            for h in (1, 4, 12):
                c.append(("monthly fine-tune vs never updated", (upd, "raw"), (base, "raw"), "ae", h))
                c.append(("monthly fine-tune vs never updated", (upd, "qt_node"), (base, "qt_node"), "winkler", h))
    for m in [x for x in MODELS if x in models]:
        c.append(("split CQR vs quantile tracking", (m, "split_node"), (m, "qt_node"), "winkler", 12))
    return c


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--block", choices=["day", "week"], default="day",
                   help="resampling unit: single days, or whole Monday-Sunday weeks (keeps within-week correlation)")
    a = p.parse_args()
    g = load(a.inp)
    days = np.array(sorted(g.date.unique()))
    D = len(days)
    rng = np.random.default_rng(a.seed)
    if a.block == "day":
        block_of_day = np.arange(D)
    else:                                                             # Monday-based calendar weeks
        dd = pd.to_datetime(days)
        monday = dd - pd.to_timedelta(dd.day_of_week, unit="D")
        block_of_day = pd.factorize(monday)[0]
    B = block_of_day.max() + 1
    draws = rng.integers(0, B, size=(a.n, B))                         # B blocks drawn with replacement
    Wb = np.zeros((a.n, B))                                           # how often each block is drawn
    np.add.at(Wb, (np.repeat(np.arange(a.n), B), draws.ravel()), 1.0)
    W = Wb[:, block_of_day]                                           # -> weight of each day

    def series(model, method, h, metric):
        x = g[(g.model == model) & (g.method == method) & (g.h == h)].set_index("date").reindex(days)
        assert x.n.notna().all(), f"missing days for {model} {method} h{h}"
        return x[f"{metric}_sum"].to_numpy(), x["n"].to_numpy(), int(x.n_seeds.min())

    rows = []
    for grp, (ma, mea), (mb, meb), metric, h in comparisons(set(g.model)):
        sa, na, ka = series(ma, mea, h, metric)
        sb, nb, kb = series(mb, meb, h, metric)
        va, vb = sa.sum() / na.sum(), sb.sum() / nb.sum()
        boot = (W @ sa) / (W @ na) - (W @ sb) / (W @ nb)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"comparison": grp, "model_a": ma, "method_a": mea, "model_b": mb, "method_b": meb,
                     "metric": "MAE" if metric == "ae" else "interval score (90%)", "h": h,
                     "minutes": h * 15, "value_a": va, "value_b": vb, "diff": va - vb,
                     "diff_pct": 100 * (va - vb) / vb, "ci95_lo": lo, "ci95_hi": hi,
                     "significant": bool(lo > 0 or hi < 0), "seeds_a": ka, "seeds_b": kb, "n_days": D,
                     "n_resamples": a.n, "rng_seed": a.seed, "block": a.block, "n_blocks": int(B)})
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(out[["comparison", "model_a", "method_a", "model_b", "method_b", "metric", "minutes", "diff",
                   "diff_pct", "ci95_lo", "ci95_hi", "significant"]].round(3).to_string(index=False))
    print(f"{D} days ({days[0]} .. {days[-1]}), {B} {a.block} blocks, {a.n} resamples, seed {a.seed}")


if __name__ == "__main__":
    main()
