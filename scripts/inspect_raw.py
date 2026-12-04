"""Inspect LargeST raw yearly files without loading a whole year into memory.

Prints the HDF5 layout of each ca_his_raw_<year>.h5, then, for the San Diego subset
(District 11 in ca_meta.csv), reads only its columns and reports the time index,
value ranges, missing data and how the 5-min data would aggregate to 15 min.

Usage: python -I scripts/inspect_raw.py <raw_dir> [years...]   (default: all present)
Writes a JSON summary per year to results/data_inspection/raw_summary_<year>.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def tree(f: h5py.File) -> list[str]:
    out = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            out.append(f"  {name}: shape={obj.shape} dtype={obj.dtype} chunks={obj.chunks} "
                       f"compression={obj.compression}")
        else:
            attrs = {k: (v.decode() if isinstance(v, bytes) else str(v))[:60] for k, v in obj.attrs.items()}
            out.append(f"  {name}/ attrs={attrs}")

    f.visititems(visit)
    return out


def summarise(path: Path, meta: pd.DataFrame, out_dir: Path) -> dict:
    year = path.stem.split("_")[-1]
    print(f"\n=== {path.name} ({path.stat().st_size / 1e9:.2f} GB) ===")
    with h5py.File(path, "r") as f:
        print("\n".join(tree(f)))
        # pandas 'fixed' frame layout: <key>/axis0 = columns, axis1 = index, block0_values
        keys = [k for k in f.keys()]
        g = f[keys[0]]
        cols = g["axis0"][:]
        idx = g["axis1"][:]
        blocks = [k for k in g.keys() if k.endswith("_values")]
        print(f"key={keys[0]!r} n_cols={len(cols)} n_rows={len(idx)} blocks={blocks}")
        disk_dtype = str(g["block0_values"].dtype)
        cols = np.array([int(c.decode() if isinstance(c, bytes) else c) for c in cols])

    ts = pd.to_datetime(idx)  # pandas stores datetime64[ns] as int64
    step = pd.Series(ts).diff().value_counts().head(3)
    print(f"time: {ts[0]} -> {ts[-1]}, steps: {step.to_dict()}")
    print("columns match ca_meta ID order:", bool(np.array_equal(cols, meta["ID"].values)))

    sd = meta[meta["District"] == 11]
    pos = np.nonzero(np.isin(cols, sd["ID"].values))[0]
    assert len(pos) == 716, len(pos)
    lo, hi = pos.min(), pos.max() + 1
    with h5py.File(path, "r") as f:
        x = f[keys[0]]["block0_values"][:, lo:hi]  # rows x SD columns only
    x = x[:, pos - lo].astype(np.float32)
    nan = np.isnan(x)
    zero = x == 0
    finite = x[~nan]
    per_node_nan = nan.mean(0)
    per_month_nan = pd.Series(nan.mean(1), index=ts).resample("MS").mean()
    # rows usable for exact 5-min -> 15-min aggregation
    n3 = (len(ts) // 3) * 3
    summ = {
        "year": int(year),
        "file_gb": round(path.stat().st_size / 1e9, 3),
        "n_rows": int(len(ts)), "n_cols_total": int(len(cols)),
        "start": str(ts[0]), "end": str(ts[-1]),
        "step_counts": {str(k): int(v) for k, v in step.items()},
        "dtype_on_disk": disk_dtype,
        "sd_nodes": int(len(pos)),
        "sd_nan_rate": float(nan.mean()),
        "sd_zero_rate": float(zero.mean()),
        "sd_nodes_all_nan": int((per_node_nan == 1).sum()),
        "sd_nodes_nan_gt_50pct": int((per_node_nan > 0.5).sum()),
        "sd_nodes_nan_gt_10pct": int((per_node_nan > 0.1).sum()),
        "sd_rows_all_nan": int(nan.all(1).sum()),
        "sd_value_quantiles_0_1_50_99_100": np.quantile(finite, [0, .01, .5, .99, 1]).round(2).tolist(),
        "sd_negative_values": int((finite < 0).sum()),
        "sd_is_integer_valued": bool(np.allclose(finite[:100000], np.round(finite[:100000]))),
        "sd_monthly_nan_rate": {k.strftime("%Y-%m"): round(float(v), 4) for k, v in per_month_nan.items()},
        "rows_divisible_by_3": len(ts) % 3 == 0,
        "sd_mean_flow_5min": float(np.nanmean(x[:n3])),
    }
    for k, v in summ.items():
        if k != "sd_monthly_nan_rate":
            print(f"{k}: {v}")
    print("monthly NaN rate:", summ["sd_monthly_nan_rate"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"raw_summary_{year}.json").write_text(json.dumps(summ, indent=2))
    return summ


def main() -> None:
    raw = Path(sys.argv[1])
    years = sys.argv[2:] or sorted(p.stem.split("_")[-1] for p in raw.glob("ca_his_raw_*.h5"))
    meta = pd.read_csv(raw / "ca_meta.csv")
    out_dir = raw.parents[1].parent / "results" / "data_inspection"
    for y in years:
        summarise(raw / f"ca_his_raw_{y}.h5", meta, out_dir)


if __name__ == "__main__":
    main()
