# Status

_Updated 2026-12-04 14:10 IST_

**Done**
- Plan (`01`), decisions and Kaggle limits (`02`); **all experiments run on Kaggle**.
- D1 raw-data inspection; D2 San Diego 15-min dataset, loader, E1/E2/E4 splits.
- Kaggle private datasets (data + code `b88d3af`); GWNet-/STID-quantile; parallel launcher.
- K1 (CPU): tests 10/10, smoke run of both models.
- K2 (T4 x2): timing. Two parallel runs = 2× throughput; AMP 2.3× faster than fp32;
  GWNet 234 s/epoch, STID 53 s/epoch; quota = 1 h per session hour.

**Running now**
- Nothing.

**Next**
1. **Your decision:** GPU schedule in `docs/03_gpu_schedule.md` (recommended: max 50 epochs, patience 10;
   41.3 h worst case; launch S4 tonight to use this week's expiring hours).
2. CPU notebooks: metrics, seasonal-naive, LightGBM-quantile, conformal methods.

**GPU hours** (quota week ends Sat 2026-12-05 00:00 UTC = 05:30 IST)

| run | accelerator | parallel runs | GPU hours |
|---|---|---|---|
| K1 cpu_tests | CPU | – | 0 |
| K2 gpu_timing | T4 x2 | 1 and 2 | 0.82 |
| **total used / quota** | | | **0.82 h / 30 h** |
