"""Cross-year analysis of the LargeST San Diego raw (5-min) data, 2017-2021.

Reads only the San Diego (District 11) columns of each yearly file with h5py, then reports:
  - which timestamps are missing for every sensor (and whether they are the DST hour),
  - per-sensor, per-month missing rate, and how many sensors are usable in every year,
  - whether missingness changes in steps (whole sensors switching off),
  - monthly mean flow on a stable sensor panel (to see the 2020 break without sensor-mix effects),
  - how often the apparent 999 cap is hit.

Usage: python -I scripts/analyse_raw_years.py <raw_dir>
Outputs (small): results/data_inspection/*.csv, *.json and results/figures/d1_*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

YEARS = [2017, 2018, 2019, 2020, 2021]
BLUE = "#257de0"          # reference palette, categorical slot 1
TEXT2 = "#666666"         # secondary text / annotations
GRID = "#e6e6e6"


def load_sd(path: Path, cols_lo: int, cols_hi: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
    with h5py.File(path, "r") as f:
        ts = pd.to_datetime(f["t/axis1"][:])
        x = f["t/block0_values"][:, cols_lo:cols_hi].astype(np.float32)
    return ts, x


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)


def main() -> None:
    raw = Path(sys.argv[1])
    root = raw.parents[1].parent
    out = root / "results" / "data_inspection"
    figs = root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(raw / "ca_meta.csv")
    sd = meta[meta.District == 11].reset_index(drop=True)
    lo, hi = int(sd.ID2.min()), int(sd.ID2.max()) + 1
    assert hi - lo == len(sd) == 716

    month_nan, month_flow_all, all_nan_rows, cap_hits, node_year_nan = [], [], {}, {}, {}
    month_flow_panel_parts = []
    xs = {}
    for y in YEARS:
        ts, x = load_sd(raw / f"ca_his_raw_{y}.h5", lo, hi)
        nan = np.isnan(x)
        rows = ts[nan.all(1)]
        all_nan_rows[y] = [str(t) for t in rows]
        cap_hits[y] = {"eq_999": int((x == 999).sum()), "ge_950": int((x >= 950).sum()),
                       "nodes_with_999": int((x == 999).any(0).sum())}
        node_year_nan[y] = nan.mean(0)
        df_nan = pd.DataFrame(nan, index=ts).resample("MS").mean()   # month x node
        month_nan.append(df_nan)
        xs[y] = (ts, x)

    node_nan = pd.DataFrame(node_year_nan, index=sd.ID.values)
    node_nan.index.name = "sensor_id"
    # Stable panel: <10% missing in every year
    panel = node_nan.index[(node_nan < 0.10).all(1)]
    panel_pos = np.nonzero(np.isin(sd.ID.values, panel))[0]
    for y in YEARS:
        ts, x = xs[y]
        m = pd.Series(np.nanmean(x[:, panel_pos], axis=1), index=ts).resample("MS").mean()
        month_flow_panel_parts.append(m)
        month_flow_all.append(pd.Series(np.nanmean(x, axis=1), index=ts).resample("MS").mean())
    del xs

    mnan = pd.concat(month_nan)                     # 60 x 716
    mnan.columns = sd.ID.values
    flow_panel = pd.concat(month_flow_panel_parts)
    flow_all = pd.concat(month_flow_all)

    # Step changes: count sensors that are fully missing per month
    dead_per_month = (mnan > 0.99).sum(1)
    # sensors switching off: first month a sensor becomes (and stays) fully missing
    went_dark = {}
    for sid in mnan.columns:
        s = (mnan[sid] > 0.99).values
        if s[-1]:
            k = len(s) - 1
            while k > 0 and s[k - 1]:
                k -= 1
            went_dark[int(sid)] = str(mnan.index[k].date())
    dark_months = pd.Series(went_dark).value_counts().sort_index()

    # DST check: are the 12 all-NaN rows the spring-forward hour (2nd Sunday of March, 02:00-02:55)?
    dst = {}
    for y, rows in all_nan_rows.items():
        r = pd.to_datetime(rows)
        dst[y] = {"n": len(r), "first": rows[0] if rows else None, "last": rows[-1] if rows else None,
                  "is_spring_forward_hour": bool(len(r) == 12 and (r.month == 3).all() and (r.hour == 2).all()
                                                  and (r.dayofweek == 6).all())}

    usable = {f"nan_lt_{int(t*100)}pct_all_years": int((node_nan < t).all(1).sum()) for t in (0.05, 0.10, 0.50)}
    summary = {
        "sensors": 716,
        "usable_sensors": usable,
        "sensors_all_nan_by_year": {y: int((node_nan[y] == 1).sum()) for y in YEARS},
        "sensors_all_nan_in_any_year": int((node_nan == 1).any(axis=1).sum()),
        "all_nan_timestamps": dst,
        "cap_999": cap_hits,
        "sensors_going_permanently_dark_by_month": {k: int(v) for k, v in dark_months.items()},
        "fully_missing_sensors_per_month": {str(k.date())[:7]: int(v) for k, v in dead_per_month.items()},
        "panel_monthly_mean_flow_5min": {str(k.date())[:7]: round(float(v), 1) for k, v in flow_panel.items()},
        "panel_size": int(len(panel)),
    }
    (out / "raw_cross_year_summary.json").write_text(json.dumps(summary, indent=2))
    node_nan.round(4).to_csv(out / "sensor_missing_rate_by_year.csv")
    pd.DataFrame({"missing_rate": mnan.mean(1), "fully_missing_sensors": dead_per_month,
                  "mean_flow_all": flow_all, "mean_flow_panel": flow_panel}).round(4).to_csv(
        out / "monthly_missing_and_flow.csv", index_label="month")

    # ---------- figures ----------
    # 1. monthly missing rate and fully-missing sensors (two separate panels, one axis each)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    ax = axes[0]
    ax.plot(mnan.index, mnan.mean(1) * 100, color=BLUE, lw=2)
    ax.set_ylabel("Missing values (%)", color=TEXT2, fontsize=9)
    ax.set_title("San Diego (716 sensors): missing data by month, raw 5-min", loc="left", fontsize=11)
    style(ax)
    ax = axes[1]
    ax.step(dead_per_month.index, dead_per_month.values, where="post", color=BLUE, lw=2)
    ax.set_ylabel("Sensors with no data\nall month", color=TEXT2, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(figs / "d1_missing_by_month.png", dpi=150)
    plt.close(fig)

    # 2. monthly mean flow on stable panel
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(flow_panel.index, flow_panel.values, color=BLUE, lw=2)
    ax.axvline(pd.Timestamp("2020-03-19"), color=TEXT2, lw=1, ls="--")
    ax.annotate("California stay-at-home order\n(19 Mar 2020)", xy=(pd.Timestamp("2020-03-19"), ax.get_ylim()[0]),
                xytext=(6, 8), textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_ylabel("Mean flow (veh / 5 min)", color=TEXT2, fontsize=9)
    ax.set_title(f"Monthly mean flow, stable panel of {len(panel)} sensors (<10% missing every year)",
                 loc="left", fontsize=11)
    style(ax)
    fig.tight_layout()
    fig.savefig(figs / "d1_monthly_mean_flow.png", dpi=150)
    plt.close(fig)

    # 3. per-sensor missing heatmap (sensors sorted by total missing), sequential single hue
    order = mnan.mean(0).sort_values(ascending=False).index
    show = mnan[order[:80]].T.values * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#a9cbf2", BLUE, "#0b3d7a"])
    im = ax.imshow(show, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    ticks = [i for i, d in enumerate(mnan.index) if d.month == 1]
    ax.set_xticks(ticks, [str(mnan.index[i].year) for i in ticks])
    ax.set_yticks([])
    ax.set_ylabel("80 sensors with most missing data", color=TEXT2, fontsize=9)
    ax.set_title("Missing share per sensor and month (%)", loc="left", fontsize=11)
    ax.tick_params(colors=TEXT2, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT2, labelsize=8)
    fig.tight_layout()
    fig.savefig(figs / "d1_missing_heatmap.png", dpi=150)
    plt.close(fig)

    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("fully_missing_sensors_per_month", "panel_monthly_mean_flow_5min")}, indent=1))
    print("fully missing per month:", summary["fully_missing_sensors_per_month"])
    print("panel flow per month (veh/5min):", summary["panel_monthly_mean_flow_5min"])


if __name__ == "__main__":
    main()
