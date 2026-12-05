"""Collect score_conformal.py outputs of many runs into result tables and figures.

Input: one or more folders, each searched recursively for score folders (monthly.csv + summary.json).
Each score folder is labelled from summary.json -> run_config: model, split, seed, strategy (default "none").

Outputs in --out:
  overall.csv     per run x method x alpha x h x panel: n-weighted MAE, RMSE, CRPS, coverage, width, Winkler
  by_year.csv     the same per calendar year of the target
  seeds.csv       mean and sd over seeds (model x split x strategy x method x alpha x h x panel)
  dispersion.csv  share of sensors > 5 pp under target, all runs stacked
  figures (PNG):  coverage_monthly_<model>_<split>.png (90%, h=4: 60 min) and winkler_<split>.png
Period filter (main results exclude COVID, decided 2026-12-05): --exclude-months 2020-03:2021-12 drops those target
months; --splits E1 keeps only those splits. Exact for every method, because all methods are causal (a month's
intervals use only earlier data), so dropping later months does not change earlier ones.
Usage: python aggregate_scores.py --in DIR [DIR ...] --out DIR [--exclude-months YYYY-MM:YYYY-MM] [--splits E1,...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["model", "split", "strategy", "seed", "method", "alpha", "h", "panel"]
METRICS = ["ae", "crps", "cov", "width", "winkler"]
# fixed method order and colours (categorical palette, slots 1-6, never cycled); other methods: tables only
PLOT_METHODS = ["raw", "split_node", "aci_node", "graph_aci", "dtaci_node", "qt_node"]
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
LABEL = {"raw": "raw model", "split_node": "split CQR (per sensor)", "aci_node": "ACI (per sensor, delayed)",
         "graph_aci": "graph-pooled ACI", "dtaci_node": "DtACI (CONTINA-style)", "qt_node": "quantile tracking"}


def load(dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    mons, disp = [], []
    for root in dirs:
        for m in sorted(root.rglob("monthly.csv")):
            if m.name.startswith("._"):
                continue
            sd = m.parent
            rc = json.loads((sd / "summary.json").read_text()).get("run_config", {})
            lab = {"model": rc.get("model", "?") + ("_seas" if rc.get("inputs") == "seasonal" else ""), "split": rc.get("split", "?"),
                   "strategy": rc.get("strategy", "none"), "seed": rc.get("seed", 0)}
            df = pd.read_csv(m).assign(**lab)
            mons.append(df)
            if (sd / "dispersion.csv").exists():
                try:
                    disp.append(pd.read_csv(sd / "dispersion.csv").assign(**lab))
                except pd.errors.EmptyDataError:                      # no rows on tiny smoke runs
                    pass
    if not mons:
        raise SystemExit("no monthly.csv found")
    return pd.concat(mons, ignore_index=True), (pd.concat(disp, ignore_index=True) if disp else pd.DataFrame())


def weighted(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    w = df.copy()
    w["se"] = w["rmse"] ** 2
    for c in METRICS + ["se"]:
        w[c] = w[c] * w["n"]
    g = w.groupby(by, dropna=False)[METRICS + ["se", "n"]].sum()
    for c in METRICS + ["se"]:
        g[c] = g[c] / g["n"]
    g["rmse"] = np.sqrt(g.pop("se"))
    return g.reset_index()


def figures(mon: pd.DataFrame, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    made = []
    sel = mon[(mon.alpha == 0.1) & (mon.h == 4) & (mon.panel == "all") & (mon.strategy == "none")]
    for (model, split), g in sel.groupby(["model", "split"]):
        g = weighted(g, ["method", "month"])
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.axhline(0.9, color="#191919", lw=1, ls="--")
        ax.text(0.0, 0.902, "target 90%", transform=ax.get_yaxis_transform(), color="#666666", va="bottom")
        for meth, col in zip(PLOT_METHODS, COLOURS):
            s = g[g.method == meth].sort_values("month")
            if len(s):
                x = pd.PeriodIndex(s.month, freq="M").to_timestamp()
                ax.plot(x, s["cov"], color=col, lw=2, label=LABEL[meth])
        ax.set_ylabel("coverage of 90% interval")
        ax.set_title(f"{model} {split}: monthly coverage, 60 min ahead, all sensors (mean over seeds)", loc="left")
        ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=8)
        fig.tight_layout()
        f = out / f"coverage_monthly_{model}_{split}.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        made.append(f.name)
    ov = weighted(mon[(mon.alpha == 0.1) & (mon.panel == "all") & (mon.strategy == "none")],
                  ["model", "split", "method", "h"])
    for split, g in ov.groupby("split"):
        models = sorted(g.model.unique())
        fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.2), sharey=True, squeeze=False)
        for ax, model in zip(axes[0], models):
            for meth, col in zip(PLOT_METHODS, COLOURS):
                s = g[(g.model == model) & (g.method == meth)].sort_values("h")
                if len(s):
                    ax.plot(s.h * 15, s.winkler, color=col, lw=2, marker="o", ms=4, label=LABEL[meth])
            ax.set_title(model, loc="left")
            ax.set_xlabel("horizon (min)")
        axes[0][0].set_ylabel("Winkler score, 90% (lower is better)")
        axes[0][-1].legend(frameon=False, fontsize=7)
        fig.suptitle(f"{split}: interval score by horizon, test period", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        f = out / f"winkler_{split}.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        made.append(f.name)
    return made


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--exclude-months", default="", help="YYYY-MM:YYYY-MM, inclusive, by target month")
    p.add_argument("--splits", default="", help="comma list of splits to keep (default all)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mon, disp = load([Path(x) for x in a.inp])
    if a.splits:
        keep = a.splits.split(",")
        mon = mon[mon.split.isin(keep)]
        disp = disp[disp.split.isin(keep)] if len(disp) else disp
    if a.exclude_months:
        lo, hi = a.exclude_months.split(":")
        mon = mon[(mon.month < lo) | (mon.month > hi)]
        if len(disp):
            disp = disp[disp.year < int(lo[:4])]   # per-year table: drop every year that touches the excluded span
    mon["year"] = mon["month"].str[:4].astype(int)
    overall = weighted(mon, KEY)
    overall.to_csv(out / "overall.csv", index=False, float_format="%.4f")
    weighted(mon, KEY + ["year"]).to_csv(out / "by_year.csv", index=False, float_format="%.4f")
    k2 = [k for k in KEY if k != "seed"]
    seeds = overall.groupby(k2)[METRICS + ["rmse"]].agg(["mean", "std"])
    seeds.columns = [f"{m}_{s}" for m, s in seeds.columns]
    seeds["n_seeds"] = overall.groupby(k2).size()
    seeds.reset_index().to_csv(out / "seeds.csv", index=False, float_format="%.4f")
    if len(disp):
        disp.to_csv(out / "dispersion.csv", index=False, float_format="%.4f")
    made = [] if a.no_figures else figures(mon, out)
    runs = mon[["model", "split", "strategy", "seed"]].drop_duplicates()
    print(f"{len(runs)} runs aggregated; figures: {made}")


if __name__ == "__main__":
    main()
