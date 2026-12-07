"""Figures for the final report, from the aggregated tables (results/tables = main scope, test to Feb 2020).

  fig_models_by_horizon.png   MAE (raw median) and 90% Winkler after quantile tracking, by horizon, per model
  fig_methods_h12.png         90% Winkler at 3 h for every conformal method and model (dot plot)
  fig_repair_by_year.png      GWNet seed 0: MAE and Winkler (quantile tracking) at 3 h by year for the repair
                              strategies (never updated, yearly retrain, monthly fine-tune) and the seasonal inputs
Models missing from the tables are skipped, so the script can run before every result is in.
Usage: python report_figures.py --tables results/tables --out results/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# fixed categorical order and colours (slots 1-6, never cycled); seasonal-naive = grey reference line
MODELS = [("gwnet_seas", "GWNet + seasonal inputs"), ("stid_seas", "STID + seasonal inputs"),
          ("lgbm_quantile", "LightGBM"), ("gwnet", "GWNet"), ("stid", "STID"),
          ("gwnet_seas+stid_seas+lgbm", "GWNet + STID (seasonal) & LightGBM, combined")]
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
REF = ("seasonal_naive", "seasonal-naive (last week)", "#8c8c8c")
METHODS = [("raw", "uncalibrated"), ("split_node", "split CQR (per sensor)"), ("aci_node", "ACI (per sensor)"),
           ("graph_aci", "graph-pooled ACI"), ("dtaci_node", "DtACI"), ("qt_node", "quantile tracking")]
HMIN = {1: 15, 2: 30, 4: 60, 12: 180}


def style():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "legend.frameon": False})


def mean_over_seeds(o: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return o.groupby(by, as_index=False)[["ae", "winkler", "cov", "crps"]].mean()


def fig_models(o: pd.DataFrame, out: Path) -> str:
    s = o[(o.strategy == "none") & (o.alpha == 0.1) & (o.panel == "all")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for ax, (meth, col, lab) in zip(axes, (("raw", "ae", "median error (MAE)"),
                                           ("qt_node", "winkler", "90% interval score after quantile tracking"))):
        g = mean_over_seeds(s[s.method == meth], ["model", "h"])
        for (m, name), c in zip(MODELS, COLOURS):
            x = g[g.model == m].sort_values("h")
            if len(x):
                ax.plot(x.h.map(HMIN), x[col], color=c, lw=2, marker="o", ms=4, label=name)
        x = g[g.model == REF[0]].sort_values("h")
        if len(x):
            ax.plot(x.h.map(HMIN), x[col], color=REF[2], lw=1.5, ls="--", label=REF[1])
        ax.set_xticks(list(HMIN.values()))
        ax.set_xlabel("forecast horizon (min)")
        ax.set_title(lab, loc="left", fontsize=9)
    axes[0].set_ylabel("lower is better")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5)
    fig.suptitle("Models compared, test Jan 2018 – Feb 2020, mean over seeds", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    f = out / "fig_models_by_horizon.png"
    fig.savefig(f, dpi=160)
    plt.close(fig)
    return f.name


def fig_methods(o: pd.DataFrame, out: Path) -> str:
    s = o[(o.strategy == "none") & (o.alpha == 0.1) & (o.panel == "all") & (o.h == 12)]
    g = mean_over_seeds(s, ["model", "method"])
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ys = list(range(len(METHODS)))[::-1]
    present = [(m, n, c) for (m, n), c in zip(MODELS, COLOURS) if m in set(g.model)]
    k = len(present)
    for j, (m, name, c) in enumerate(present):
        off = (j - (k - 1) / 2) * 0.12
        v = [g[(g.model == m) & (g.method == me)].winkler.mean() for me, _ in METHODS]
        ax.scatter(v, [y + off for y in ys], s=40, color=c, edgecolor="white", linewidth=1.2, zorder=3, label=name)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in METHODS])
    ax.set_xlabel("90% interval score at 3 h ahead (lower is better)")
    fig.legend(loc="lower center", ncol=min(k, 4), fontsize=7.5)
    ax.set_title("Calibration methods by model, 3 h ahead, test Jan 2018 – Feb 2020", loc="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    f = out / "fig_methods_h12.png"
    fig.savefig(f, dpi=160)
    plt.close(fig)
    return f.name


def fig_repair(b: pd.DataFrame, out: Path) -> str | None:
    s = b[(b.alpha == 0.1) & (b.panel == "all") & (b.h == 12)]
    # colour = model (as in the other figures); strategy = fill: solid never updated, hatched yearly retrain,
    # outline only monthly fine-tune
    G, GS = "#f2a600", "#257de0"
    rows = [("GWNet, never updated", (s.model == "gwnet") & (s.seed == 0) & (s.strategy == "none"),
             dict(color=G, edgecolor=G)),
            ("GWNet, yearly retrain", (s.model == "gwnet") & (s.seed == 0) & (s.strategy == "yearly_retrain"),
             dict(color="white", edgecolor=G, hatch="////", linewidth=1.2)),
            ("GWNet, monthly fine-tune", (s.model == "gwnet") & (s.seed == 0) & (s.strategy == "monthly_finetune"),
             dict(color="white", edgecolor=G, linewidth=1.6)),
            ("GWNet + seasonal inputs, never updated", (s.model == "gwnet_seas") & (s.strategy == "none"),
             dict(color=GS, edgecolor=GS))]
    rows = [(n, m, c) for n, m, c in rows if m.any()]
    if len(rows) < 2:
        return None
    years = sorted(s.year.unique())
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    w = 0.8 / len(rows)
    for ax, (meth, col, lab) in zip(axes, (("raw", "ae", "median error at 3 h"),
                                           ("qt_node", "winkler", "interval score at 3 h, quantile tracking"))):
        for j, (name, mask, c) in enumerate(rows):
            g = s[mask & (s.method == meth)].groupby("year")[col].mean()
            ax.bar([i + (j - (len(rows) - 1) / 2) * w for i in range(len(years))],
                   [g.get(y, float("nan")) for y in years], width=w * 0.92, label=name, **c)
        ax.set_xticks(range(len(years)))
        ax.set_xticklabels([str(y) if y < 2020 else "Jan–Feb 2020" for y in years])
        ax.set_title(lab, loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("lower is better")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(rows), fontsize=7.5)
    fig.suptitle("Repair strategies vs seasonal inputs, by test year (seed 0 for the repair runs)", x=0.01,
                 ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    f = out / "fig_repair_by_year.png"
    fig.savefig(f, dpi=160)
    plt.close(fig)
    return f.name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tables", default="results/tables")
    p.add_argument("--out", default="results/figures")
    a = p.parse_args()
    t, out = Path(a.tables), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    o = pd.read_csv(t / "overall.csv")
    b = pd.read_csv(t / "by_year.csv")
    made = [fig_models(o, out), fig_methods(o, out), fig_repair(b, out)]
    print("made", [m for m in made if m])


if __name__ == "__main__":
    main()
