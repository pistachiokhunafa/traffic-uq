# Results summary

One row per finished run; mirrors `results_summary.csv`. Coverage/width are for nominal 80% and 90%
intervals, averaged over test months, nodes and horizons unless the row says otherwise.
Flow units: vehicles per 5 min, averaged over each 15-min step (LargeST convention: `resample("15T").mean()`).

| date | exp | model | train | calib | test | conformal | seed | where | MAE | CRPS | cov80 | width80 | cov90 | width90 | runtime_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

| 2026-12-04 | S1 | GWNet-quantile | 2017-01..10 | 2017-12 | 2018-2021 | none (raw) | 0 | Kaggle T4 (2 parallel) | 20.9 | 12.73 | 0.728 | – | 0.841 | – | 179.1 |
| 2026-12-04 | S1 | GWNet-quantile | 2017-01..10 | 2017-12 | 2018-2021 | none (raw) | 1 | Kaggle T4 (2 parallel) | 20.33 | 12.53 | 0.722 | – | 0.835 | – | 193.9 |
| 2026-12-05 | S3 (E2) | GWNet-quantile | 2019-01..10 | 2019-12 | 2020-2021 | none (raw) | 1 | Kaggle T4 (2 parallel) | 23.57 | 14.74 | 0.672 | – | 0.791 | – | 199.6 |
| 2026-12-05 | S3 (E2) | GWNet-quantile | 2019-01..10 | 2019-12 | 2020-2021 | none (raw) | 2 | Kaggle T4 (2 parallel) | 22.56 | 13.77 | 0.716 | – | 0.833 | – | 190.8 |
| 2026-12-05 | S4 (E4) | GWNet-quantile | 2017-01..2019-10 | 2019-12 | 2020-2021 | none (raw) | 0 | Kaggle T4 (2 parallel) | 22.64 | 14.25 | 0.662 | – | 0.782 | – | 489.0 |
| 2026-12-05 | S4 (E4) | GWNet-quantile | 2017-01..2019-10 | 2019-12 | 2020-2021 | none (raw) | 1 | Kaggle T4 (2 parallel) | 21.95 | 13.55 | 0.673 | – | 0.797 | – | 592.4 |
| 2026-12-05 | S6 (E1) | STID-quantile | 2017-01..10 | 2017-12 | 2018-2021 | none (raw) | 0 | Kaggle T4 (2 parallel queues) | 20.84 | 12.76 | 0.732 | – | 0.846 | – | 32.8 |
| 2026-12-05 | S6 (E1) | STID-quantile | 2017-01..10 | 2017-12 | 2018-2021 | none (raw) | 1 | Kaggle T4 (2 parallel queues) | 20.64 | 12.57 | 0.741 | – | 0.853 | – | 37.5 |
| 2026-12-05 | S6 (E1) | STID-quantile | 2017-01..10 | 2017-12 | 2018-2021 | none (raw) | 2 | Kaggle T4 (2 parallel queues) | 20.92 | 12.77 | 0.724 | – | 0.838 | – | 29.4 |
| 2026-12-05 | S2 (E1) | GWNet-quantile | 2017-01..10 | 2017-12 | 2018-2021 | none (raw) | 2 | Kaggle T4 (2 parallel queues) | 19.69 | 11.88 | 0.752 | – | 0.861 | – | 197.1 |
| 2026-12-05 | S2 (E2) | GWNet-quantile | 2019-01..10 | 2019-12 | 2020-2021 | none (raw) | 0 | Kaggle T4 (2 parallel queues) | 22.45 | 13.86 | 0.705 | – | 0.820 | – | 190.9 |
| 2026-12-05 | S2 (E2) | STID-quantile | 2019-01..10 | 2019-12 | 2020-2021 | none (raw) | 0 | Kaggle T4 (2 parallel queues) | 23.32 | 14.30 | 0.694 | – | 0.813 | – | 31.2 |
| 2026-12-05 | S2 (E2) | STID-quantile | 2019-01..10 | 2019-12 | 2020-2021 | none (raw) | 1 | Kaggle T4 (2 parallel queues) | 23.31 | 14.31 | 0.701 | – | 0.819 | – | 36.3 |
| 2026-12-05 | S2 (E2) | STID-quantile | 2019-01..10 | 2019-12 | 2020-2021 | none (raw) | 2 | Kaggle T4 (2 parallel queues) | 23.80 | 14.83 | 0.661 | – | 0.784 | – | 32.0 |
| 2026-12-05 | S11 (E1) | GWNet-quantile + seasonal inputs | 2017-01..10 | 2017-12 | 2018-2021 | none (raw) | 0 | Kaggle T4 (2 parallel queues) | 14.58 | 8.71 | 0.776 | – | 0.887 | – | 189.7 |
| 2026-12-05 | S11 (E1) | GWNet-quantile + seasonal inputs | 2017-01..10 | 2017-12 | 2018-2021 | none (raw) | 1 | Kaggle T4 (2 parallel queues) | 14.52 | 8.70 | 0.778 | – | 0.887 | – | 198.7 |
| 2026-12-05 | S5 (E4) | GWNet-quantile | 2017-01..2019-10 | 2019-12 | 2020-2021 | none (raw) | 2 | Kaggle T4 (2 parallel queues) | 21.09 | 12.89 | 0.703 | – | 0.820 | – | 553.7 |
| 2026-12-05 | S5 (E4) | STID-quantile | 2017-01..2019-10 | 2019-12 | 2020-2021 | none (raw) | 0 | Kaggle T4 (2 parallel queues) | 23.06 | 14.00 | 0.703 | – | 0.823 | – | 50.4 |
| 2026-12-05 | S5 (E4) | STID-quantile | 2017-01..2019-10 | 2019-12 | 2020-2021 | none (raw) | 1 | Kaggle T4 (2 parallel queues) | 22.45 | 13.57 | 0.711 | – | 0.831 | – | 67.8 |
| 2026-12-05 | S5 (E4) | STID-quantile | 2017-01..2019-10 | 2019-12 | 2020-2021 | none (raw) | 2 | Kaggle T4 (2 parallel queues) | 23.07 | 14.24 | 0.704 | – | 0.823 | – | 88.0 |

S1 rows: uncalibrated quick metrics from training (mean over horizons 1–12, whole test period 2018–2021, all sensors); widths, RMSE and conformal methods come with the scoring run. Per-horizon numbers: `kaggle_runs/s1_gwnet_E1/`.
Uncalibrated 90% coverage falls from 0.90 (h=1) to 0.80 (h=12) in test vs 0.86–0.87 at h=12 in validation: drift after 2017.

## MAIN RESULTS (no COVID): E1, test Jan 2018 – Feb 2020, 90% interval, all sensors
March 2020 – December 2021 is excluded (decision 2026-12-05, `docs/02_decisions_and_setup.md`). Tables:
`tables/` (main), `tables_covid_appendix/` (all months, E1/E2/E4). Figures: `figures/` (main),
`figures/covid_appendix/`. Winkler h=1 / 4 / 12 (coverage h=12):

| method | **GWNet + seasonal inputs** (2 seeds) | GWNet (3 seeds) | STID (3 seeds) | LightGBM (1 seed) |
|---|---|---|---|---|
| raw | 69.1 / 87.0 / 104.9 (0.883) | 73.8 / 100.8 / 139.0 (0.859) | 74.6 / 100.6 / 138.9 (0.877) | 74.7 / 97.3 / 115.9 (0.881) |
| split CQR per sensor | 74.6 / 92.3 / 110.2 (0.916) | 79.1 / 104.6 / 137.5 (0.900) | 79.8 / 104.8 / 139.9 (0.900) | 80.0 / 102.6 / 121.8 (0.920) |
| ACI per sensor, delayed | 82.7 / 100.4 / 119.0 | 87.0 / 112.0 / 143.7 | 87.7 / 111.8 / 145.1 | 88.0 / 109.8 / 128.1 |
| graph-pooled ACI | 82.2 / 99.8 / 122.4 | 86.5 / 111.2 / 143.0 | 87.2 / 111.0 / 144.6 | 87.5 / 109.2 / 126.9 |
| DtACI (CONTINA-style) | 74.6 / 94.4 / 116.7 (0.880) | 79.0 / 105.7 / 140.6 (0.879) | 79.6 / 105.5 / 141.6 (0.878) | 79.9 / 103.4 / 124.3 (0.877) |
| **quantile tracking** | **68.7 / 86.4 / 103.6** | 73.2 / 98.1 / 127.9 | 73.9 / 98.0 / 129.8 | 74.2 / 96.0 / 113.5 |

MAE (raw median) h=1 / 2 / 4 / 12: **GWNet + seasonal 11.9 / 13.1 / 14.3 / 16.8**; GWNet 12.7 / 14.4 / 16.7 / 21.9;
STID 12.8 / 14.5 / 16.6 / 22.0; LightGBM 12.6 / 14.2 / 15.8 / 17.9; seasonal-naive 23.7.
CRPS h=12: GWNet + seasonal 10.2, LightGBM 11.0, GWNet 13.3. Sensors > 5 pp under target at h=12, raw:
GWNet + seasonal 8.7% (2018) / 14.0% (2019) vs GWNet 20.6% / 32.9%.
E3 yearly retrain (GWNet seed 0, T1): see EXPERIMENT_LOG (2019 MAE h=12 23.9 -> 21.6).

**Best forecaster (2026-12-07, M4):** GWNet+seas & STID+seas & LightGBM, 3 seeds: MAE h=1/4/12 11.54 / 13.76 / 15.97;
Winkler QT 67.0 / 83.2 / 98.1 (raw 99.1, cov 0.909). STID+seas & LightGBM (M3): 11.69 / 14.05 / 16.27; QT 68.1 / 84.8 / 99.9.

**STID+seas monthly fine-tune (2026-12-07, S14/N8, seed 0):** MAE h=1/4/12 11.58 / 13.89 / 16.30 (never updated
11.74 / 14.12 / 16.61, all sig.); Winkler QT 67.3 / 84.6 / 103.9 (never 68.5 / 85.6 / 102.5; 3 h n.s.).

**Bootstrap 95% CIs (2026-12-06, `tables/bootstrap_ci.csv`):** QT beats raw for all models and horizons (21/21
significant); graph-pooled ACI vs per-sensor ACI −0.3 to −1.1% for 6 models (significant), +3.0% for GWNet+seas
(significant, worse); combination − GWNet+seas at 3 h: QT −3.06 [−3.67, −2.41]; STID+seas vs GWNet+seas within
seed noise (tied).

**Added 2026-12-06 (M1, N7c, T2b, N7d):**
- GWNet + seasonal inputs, now 3 seeds (N7d added seed 2): MAE 11.86 / 14.29 / 16.75 (seed std 0.09 at h=12);
  Winkler h=12 raw 104.7 (0.886), QT 103.4, split per sensor 110.0, ACI 118.8, graph-pooled ACI 122.3, DtACI 116.5.
- Combination GWNet+seas & LightGBM (2 seeds): MAE h=1/4/12 **11.7 / 14.1 / 16.3**; Winkler QT 67.8 / 84.8 / **100.3**
  (raw 101.2, cov 0.905). Best overall.
- **STID + seasonal inputs** (3 seeds): MAE 11.8 / 14.2 / 16.6 (best single model); Winkler h=1/4/12: raw
  69.1 / 86.3 / 103.9 (0.889), split per sensor 74.6 / 91.7 / 109.2, ACI per sensor 82.6 / 99.6 / 117.2,
  graph-pooled ACI 82.1 / 99.0 / 115.9, DtACI 74.6 / 93.6 / 114.6, **QT 68.7 / 85.7 / 102.5**.
- Repair strategies, seed 0, h=12, whole test period, MAE / Winkler QT: GWNet never 22.8 / 131.6, yearly retrain
  21.4 / 124.0, **monthly fine-tune 18.7 / 112.4**; STID never 22.0 / 131.1, yearly 21.1 / 125.4, **monthly
  18.5 / 114.4**.

**The sections below are older and include COVID months (full test periods); they now belong to the COVID appendix.**

## Conformal methods, GWNet E1 (N1; 2 seeds; 90% interval; test 2018–2021; all sensors)
Full tables: `tables/overall.csv`, `tables/by_year.csv`, `tables/seeds.csv`, `tables/dispersion.csv`.
Figures: `figures/coverage_monthly_gwnet_E1.png`, `figures/winkler_E1.png`.

| method | coverage h=1 / 4 / 12 | width h=4 | Winkler h=1 / 4 / 12 |
|---|---|---|---|
| raw | 0.898 / 0.856 / 0.801 | 63.4 | 73.6 / 111.3 / 181.7 |
| split CQR (per sensor) | 0.894 / 0.876 / 0.854 | 76.2 | 82.6 / 117.8 / 177.5 |
| ACI global | 0.899 / 0.899 / 0.899 | 71.0 | 73.5 / 109.3 / 171.8 |
| ACI per sensor (delayed) | 0.899 / 0.899 / 0.899 | 82.5 | 97.2 / 131.4 / 187.1 |
| graph-pooled ACI | 0.899 / 0.899 / 0.899 | 81.6 | 96.9 / 130.8 / 182.9 |
| DtACI (CONTINA-style) | 0.895 / 0.890 / 0.876 | 83.2 | 82.3 / 117.9 / 174.2 |
| quantile tracking | 0.899 / 0.899 / 0.899 | 72.8 | 72.9 / 106.5 / 154.5 |

## Conformal methods, STID E1 (N4; 3 seeds) and LightGBM E2 (L3+L4; 1 seed) — 90% interval, all sensors
Winkler h=1 / 4 / 12 (coverage h=12). GWNet E2 (N2, 2 seeds) for comparison. Figures:
`figures/coverage_monthly_stid_E1.png`, `figures/coverage_monthly_lgbm_quantile_E2.png`, `figures/winkler_E1.png`, `figures/winkler_E2.png`.

| method | STID E1 (test 2018–21) | LightGBM E2 (test 2020–21) | GWNet E2 (test 2020–21) |
|---|---|---|---|
| raw | 75.1 / 112.9 / 176.3 (0.822) | 67.5 / 89.2 / 109.0 (0.870) | 70.9 / 115.2 / 226.1 (0.750) |
| split CQR (per sensor) | 84.1 / 119.9 / 176.7 (0.851) | 68.0 / 90.6 / 112.4 (0.938) | 71.3 / 114.6 / 211.7 (0.802) |
| ACI per sensor (delayed) | 98.6 / 132.8 / 186.8 | 68.2 / 87.5 / 105.2 | 71.4 / 112.6 / 199.5 |
| graph-pooled ACI | 98.3 / 131.9 / 184.3 | 68.1 / 87.4 / 104.6 | 71.3 / 111.7 / 193.9 |
| DtACI (CONTINA-style) | 83.7 / 119.0 / 171.7 (0.876) | 67.8 / 88.5 / 108.6 (0.875) | 71.0 / 113.2 / 196.3 (0.872) |
| **quantile tracking** | **74.3 / 107.7 / 153.2** | **67.1 / 86.3 / 104.2** | **70.2 / 109.5 / 179.0** |

Point accuracy (raw median, MAE h=1 / 4 / 12): LightGBM E2 11.5 / 14.6 / 17.1 vs GWNet E2 12.3 / 18.9 / 31.9
(2020: 17.0 vs 34.9 at h=12). LightGBM's same-time-last-week features follow the 2020 level shift, which the
neural models' 3-hour input window cannot see.

LightGBM E1 (L2, test 2018–21): MAE h=4 / 12 15.3 / 17.7 (GWNet E1 18.0 / 26.6); Winkler h=12 raw 113.9,
quantile tracking 109.8, graph-pooled ACI 134.1 (GWNet E1: 181.7 / 154.5 / 182.9). The LightGBM advantage is
not only a COVID effect.

## GPU timing (K2, Kaggle T4 x2, AMP, 2 epochs)
| model | split | mode | s/epoch (train+val) | GPU mem | predict E1 test |
|---|---|---|---|---|---|
| GWNet | E1 | alone | 227 | 6.0 GB | 477 s |
| GWNet | E1 | alone, fp32 | 533 | 10.8 GB | – |
| GWNet | E1 ‖ E2 | 2 parallel | 234 / 214 | 6.0 GB | – |
| STID | E1 | alone | 53 | 1.6 GB | 123 s |
| STID | E1 ‖ E2 | 2 parallel | 53 / 49 | 1.6 GB | – |

Details: `kaggle_runs/k2_gpu_timing/k2_timing.csv`. GPU hours used: 0.82 h for the 48.5-min session.

## Data (D1, raw 5-min, San Diego 716 sensors)

| year | missing % | sensors with no data | sensors >10% missing | median flow (veh/5 min) | stable-panel mean flow (veh/5 min) |
|---|---|---|---|---|---|
| 2017 | 2.7 | 11 | 36 | 222 | see `data_inspection/monthly_missing_and_flow.csv` |
| 2018 | 1.4 | 8 | 11 | 223 | |
| 2019 | 2.2 | 0 | 32 | 220 | |
| 2020 | 4.1 | 19 | 45 | 166 | Apr 2020: 133 (−48% vs Apr 2019) |
| 2021 | 6.0 | 43 | 43 | 201 | |

Stable panel: 633 sensors with <5% missing in every year. Figures: `figures/d1_missing_by_month.png`,
`figures/d1_monthly_mean_flow.png`, `figures/d1_missing_heatmap.png`.


## Dataset (D2, 15-min, San Diego)
175,296 steps (2017-01-01 → 2021-12-31) × 716 sensors; 633-sensor stable panel. Splits and per-split
missing rates: `data_inspection/d2_splits.csv`.

| split | train | calib | test | train samples | test samples |
|---|---|---|---|---|---|
| E1 | 2017-01…10 | 2017-12 | 2018–2021 | 29,161 | 140,245 |
| E2 | 2019-01…10 | 2019-12 | 2020–2021 | 29,161 | 70,165 |
| E4 | 2017-01…2019-10 | 2019-12 | 2020–2021 | 99,241 | 70,165 |
