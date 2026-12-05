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

S1 rows: uncalibrated quick metrics from training (mean over horizons 1–12, whole test period 2018–2021, all sensors); widths, RMSE and conformal methods come with the scoring run. Per-horizon numbers: `kaggle_runs/s1_gwnet_E1/`.
Uncalibrated 90% coverage falls from 0.90 (h=1) to 0.80 (h=12) in test vs 0.86–0.87 at h=12 in validation: drift after 2017.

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
