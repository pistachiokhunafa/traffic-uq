"""Holiday and time-of-day breakdowns of the main results (test Jan 2018 - Feb 2020), from small result files.

1. Holidays (per-day files from score_daily.py, all models): days split into
     holiday   one of the 13 flagged days a year (US federal + day after Thanksgiving, Dec 24, Dec 31)
     echo      a normal day whose yesterday or same weekday last week was a holiday (the seasonal inputs then
               carry holiday traffic into a normal day)
     normal    everything else
   Pooled MAE (median forecast), interval score and coverage (90%) per model (seed-averaged), method and horizon.
   -> results/tables/holiday_effect.csv
2. Time of day (hourly.csv of score_conformal.py): coverage and width of the 90% interval by target hour, for the
   runs whose test predictions stop at Feb 2020 (STID+seas, its combinations, the fine-tune).
   -> results/tables/hourly_calibration.csv, results/figures/fig_hourly_coverage.png
Usage: python holiday_hour_analysis.py --daily results/kaggle_runs/b_daily --runs results/kaggle_runs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from bootstrap_ci import label, load  # noqa: E402
from trafficuq.data import holiday_days  # noqa: E402

HOURLY_MODELS = {"gwnet_seas+stid_seas+lgbm": "GWNet + STID (seasonal) & LightGBM", "stid_seas": "STID + seasonal"}


def day_type(dates: pd.Series) -> pd.Series:
    hol = holiday_days("2017-12-01", "2020-03-31")
    d = pd.to_datetime(dates).dt.date
    prev = (pd.to_datetime(dates) - pd.Timedelta(days=1)).dt.date
    week = (pd.to_datetime(dates) - pd.Timedelta(days=7)).dt.date
    t = np.where(d.isin(hol), "holiday", np.where(prev.isin(hol) | week.isin(hol), "echo", "normal"))
    return pd.Series(t, index=dates.index)


def holidays(daily_dir: str, out: Path) -> pd.DataFrame:
    g = load([daily_dir])
    g = g[~g.model.str.contains("#")]
    g["day_type"] = day_type(g.date)
    a = g.groupby(["model", "method", "h", "day_type"], as_index=False)[
        ["n", "ae_sum", "winkler_sum", "cov_sum", "width_sum"]].sum()
    a["days"] = g.groupby(["model", "method", "h", "day_type"]).date.nunique().values
    for k in ("ae", "winkler", "cov", "width"):
        a[k] = a[f"{k}_sum"] / a.n
    a = a[["model", "method", "h", "day_type", "days", "n", "ae", "winkler", "cov", "width"]]
    a.to_csv(out / "holiday_effect.csv", index=False, float_format="%.4f")
    return a


def hourly(runs_dir: str, out_t: Path, out_f: Path) -> pd.DataFrame:
    parts = []
    for f in Path(runs_dir).rglob("hourly.csv"):
        rcf, sf = f.parent / "run_config.json", f.parent / "summary.json"
        rc = json.loads(rcf.read_text()) if rcf.exists() else json.loads(sf.read_text()).get("run_config", {})
        if "test_trimmed_before" not in rc and "combination" not in rc and rc.get("strategy") != "monthly_finetune":
            continue                                                  # test runs past Feb 2020: not in scope
        if rc.get("combination") and "stid_seas" not in rc.get("model", ""):
            continue                                                  # GWNet+seas & LGBM covers 2018-2021
        x = pd.read_csv(f)
        x["model"] = label(rc)
        x["seed"] = rc.get("seed", 0)
        parts.append(x)
    df = pd.concat(parts, ignore_index=True)
    df = df[df.alpha == 0.1]
    df["cov_n"], df["width_n"] = df["cov"] * df.n, df.width * df.n
    h = df.groupby(["model", "method", "h", "hour"], as_index=False)[["cov_n", "width_n", "n"]].sum()
    h["cov"], h["width"] = h.cov_n / h.n, h.width_n / h.n
    h["seeds"] = df.groupby(["model", "method", "h", "hour"]).seed.nunique().values
    h = h[["model", "method", "h", "hour", "seeds", "n", "cov", "width"]]
    h.to_csv(out_t / "hourly_calibration.csv", index=False, float_format="%.4f")

    # figure: rows = models, cols = coverage / width; lines = methods (fixed categorical order)
    meth = [("raw", "uncalibrated", "#257de0"), ("split_node", "split CQR (per sensor)", "#f47230"),
            ("qt_node", "quantile tracking", "#00b894")]
    fig, axes = plt.subplots(len(HOURLY_MODELS), 2, figsize=(9.6, 3.0 * len(HOURLY_MODELS)), sharex=True)
    for r, (m, name) in enumerate(HOURLY_MODELS.items()):
        for me, lab, col in meth:
            x = h[(h.model == m) & (h.method == me) & (h.h == 12)].sort_values("hour")
            axes[r, 0].plot(x.hour, x["cov"], color=col, lw=2, label=lab)
            axes[r, 1].plot(x.hour, x.width, color=col, lw=2, label=lab)
        axes[r, 0].axhline(0.9, color="#8c8c8c", lw=1, ls="--")
        axes[r, 0].set_title(f"{name}: coverage of the 90% interval", loc="left", fontsize=9)
        axes[r, 1].set_title(f"{name}: interval width", loc="left", fontsize=9)
        axes[r, 0].set_ylabel("coverage")
        axes[r, 1].set_ylabel("width (flow)")
    for ax in axes[-1]:
        ax.set_xlabel("hour of day (target time)")
        ax.set_xticks(range(0, 24, 3))
    hd, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("By hour of day, 3 h ahead, test Jan 2018 – Feb 2020 (dashed: 90% target)", x=0.01, ha="left",
                 fontsize=10)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e6e6e6", lw=0.6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_f / "fig_hourly_coverage.png", dpi=160)
    plt.close(fig)
    return h


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--daily", default="results/kaggle_runs/b_daily")
    p.add_argument("--runs", default="results/kaggle_runs")
    p.add_argument("--tables", default="results/tables")
    p.add_argument("--figures", default="results/figures")
    a = p.parse_args()
    hol = holidays(a.daily, Path(a.tables))
    hr = hourly(a.runs, Path(a.tables), Path(a.figures))
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        x = hol[hol.method.isin(["raw", "qt_node"]) & hol.h.isin([4, 12])]
        print(x.pivot_table(index=["model", "h"], columns=["method", "day_type"], values=["ae", "winkler", "cov"])
              .round(3).to_string())
        print(hol.groupby("day_type").days.max().to_dict())
        y = hr[(hr.h == 12) & hr.method.isin(["raw", "split_node", "qt_node"])]
        print(y.pivot_table(index=["model", "method"], columns="hour", values="cov").round(3).iloc[:, ::2].to_string())
        print(y.groupby(["model", "method"])["cov"].agg(["min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
