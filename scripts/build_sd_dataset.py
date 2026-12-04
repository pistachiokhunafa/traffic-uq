"""D2: build the LargeST San Diego 15-min dataset for 2017-2021.

Reads only the San Diego (District 11) columns of each raw yearly file and writes, to
data/processed/sd/ (git-ignored):
  flow.npy        float32 (T, 716)  15-min flow, veh per 5 min averaged over the 15 min; NaN = missing
  n_obs.npy       uint8   (T, 716)  number of observed 5-min values in each 15-min bin (0..3)
  time.npy        int64   (T,)      timestamps, ns since epoch (local time, as in LargeST)
  calendar.csv    time features per step: year, month, day, tod (0..95), dow (0=Mon), holiday
  adj.npy         float32 (716, 716) LargeST road-network adjacency, San Diego block, as given
  meta.csv        the 716 sensors (ca_meta.csv rows, District 11), in column order
  panel.npy       bool (716,)  stable panel: <5% missing (raw 5-min) in every year 2017-2021
  build_info.json shapes, checks, source file sizes
It also checks that, after LargeST's fillna(0), 2019 matches LargeST's own processing exactly.

Usage: python -I scripts/build_sd_dataset.py <raw_dir> <out_dir>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trafficuq.aggregate import to_15min  # noqa: E402

YEARS = [2017, 2018, 2019, 2020, 2021]
DISTRICT = 11


def main() -> None:
    t_start = time.time()
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(raw / "ca_meta.csv")
    sd = meta[meta.District == DISTRICT].reset_index(drop=True)
    lo, hi = int(sd.ID2.min()), int(sd.ID2.max()) + 1
    assert hi - lo == len(sd) == 716 and (np.diff(sd.ID2.values) == 1).all()

    flows, nobs, times, year_miss5 = [], [], [], {}
    checks = {}
    for y in YEARS:
        with h5py.File(raw / f"ca_his_raw_{y}.h5", "r") as f:
            cols = np.array([int(c) for c in f["t/axis0"][lo:hi]])
            assert np.array_equal(cols, sd.ID.values), f"{y}: column order differs from ca_meta"
            ts5 = pd.to_datetime(f["t/axis1"][:])
            x5 = f["t/block0_values"][:, lo:hi].astype(np.float32)
        assert ts5[0] == pd.Timestamp(f"{y}-01-01 00:00") and (np.diff(ts5.asi8) == 300 * 10**9).all()
        year_miss5[y] = np.isnan(x5).mean(0)
        x15, n15 = to_15min(x5)
        ts15 = ts5[::3]
        if y == 2019:
            # LargeST reference: pandas resample mean, round, fillna(0); compare on all 716 columns
            ref = pd.DataFrame(x5.astype(np.float64), index=ts5).resample("15min").mean().round(0).fillna(0)
            ours = np.nan_to_num(x15, nan=0.0)
            checks["largest_2019_exact_match"] = bool(np.array_equal(ref.values.astype(np.float32), ours))
            checks["largest_2019_max_abs_diff"] = float(np.abs(ref.values - ours).max())
            checks["largest_2019_index_match"] = bool(ref.index.equals(ts15))
            del ref
        flows.append(x15)
        nobs.append(n15)
        times.append(ts15)
        print(f"{y}: {x15.shape}, 15-min missing {np.isnan(x15).mean():.4f}, "
              f"partial bins {((n15 > 0) & (n15 < 3)).mean():.4f}", flush=True)
        del x5

    flow = np.concatenate(flows)
    n_obs = np.concatenate(nobs)
    t = pd.DatetimeIndex(np.concatenate([ti.asi8 for ti in times]))
    assert t.is_monotonic_increasing and t.is_unique
    assert (np.diff(t.asi8) == 900 * 10**9).all(), "15-min index has gaps"

    hol = USFederalHolidayCalendar().holidays(start="2017-01-01", end="2021-12-31")
    cal = pd.DataFrame({
        "year": t.year, "month": t.month, "day": t.day,
        "tod": (t.hour * 4 + t.minute // 15).astype(np.int16),
        "dow": t.day_of_week.astype(np.int8),
        "holiday": t.normalize().isin(hol).astype(np.int8),
    })
    miss5 = pd.DataFrame(year_miss5)
    panel = (miss5 < 0.05).all(axis=1).values

    adj_full = np.load(raw / "ca_rn_adj.npy", mmap_mode="r", allow_pickle=False)
    adj = np.asarray(adj_full[lo:hi, lo:hi], dtype=np.float32)

    np.save(out / "flow.npy", flow)
    np.save(out / "n_obs.npy", n_obs)
    np.save(out / "time.npy", t.asi8)
    np.save(out / "adj.npy", adj)
    np.save(out / "panel.npy", panel)
    cal.to_csv(out / "calendar.csv", index=False)
    sd.to_csv(out / "meta.csv", index=False)

    per_year = {}
    for y in YEARS:
        m = (cal.year == y).values
        fy = flow[m]
        per_year[y] = {
            "steps": int(m.sum()),
            "missing_rate_15min": round(float(np.isnan(fy).mean()), 5),
            "missing_rate_15min_panel": round(float(np.isnan(fy[:, panel]).mean()), 5),
            "partial_bins_rate": round(float(((n_obs[m] > 0) & (n_obs[m] < 3)).mean()), 5),
            "mean_flow": round(float(np.nanmean(fy)), 2),
            "mean_flow_panel": round(float(np.nanmean(fy[:, panel])), 2),
            "zero_rate_of_observed": round(float((fy == 0).sum() / (~np.isnan(fy)).sum()), 5),
        }
    info = {
        "shape_flow": list(flow.shape),
        "start": str(t[0]), "end": str(t[-1]),
        "sensors": int(flow.shape[1]), "panel_sensors": int(panel.sum()),
        "holiday_days": int(cal.loc[cal.holiday == 1, ["year", "month", "day"]].drop_duplicates().shape[0]),
        "adj_offdiag_edges": int(((adj != 0) & ~np.eye(len(adj), dtype=bool)).sum()),
        "adj_self_loops": int((np.diag(adj) != 0).sum()),
        "checks": checks,
        "per_year": per_year,
        "unit": "vehicles per 5 min, averaged over each 15-min bin, rounded (LargeST convention)",
        "missing": "NaN where none of the 3 five-minute values was observed (LargeST uses fillna(0))",
        "time_zone": "local time as stored by LargeST; spring-forward hour present and empty",
        "build_seconds": round(time.time() - t_start, 1),
    }
    (out / "build_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
