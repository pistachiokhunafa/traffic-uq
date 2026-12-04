"""D2: describe the experiment splits (sample counts, missing rate, mean flow, train scaler).

Usage: python -I scripts/describe_splits.py <processed_dir>
Writes results/data_inspection/d2_splits.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trafficuq.data import SPLITS, Scaler, load_sd, period_bounds, split_origins  # noqa: E402

d = load_sd(sys.argv[1])
rows = []
for name, sp in SPLITS.items():
    o = split_origins(d.time, sp)
    ta, tb = period_bounds(d.time, *sp.train)
    sc = Scaler.fit(d.flow, ta, tb)
    for part in ("train", "val", "calib", "test"):
        a, b = period_bounds(d.time, *getattr(sp, part))
        f = np.asarray(d.flow[a:b])
        rows.append({"split": name, "part": part, "start": getattr(sp, part)[0], "end": getattr(sp, part)[1],
                     "steps": b - a, "origins": len(o[part]),
                     "missing_rate": round(float(np.isnan(f).mean()), 4),
                     "missing_rate_panel": round(float(np.isnan(f[:, d.panel]).mean()), 4),
                     "mean_flow": round(float(np.nanmean(f)), 1),
                     "scaler_mean": round(sc.mean, 2), "scaler_std": round(sc.std, 2)})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "data_inspection" / "d2_splits.csv", index=False)
print(df.to_string(index=False))
