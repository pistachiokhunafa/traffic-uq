# Results summary

One row per finished run; mirrors `results_summary.csv`. Coverage/width are for nominal 80% and 90%
intervals, averaged over test months, nodes and horizons unless the row says otherwise.
Flow units: vehicles per 5 min, averaged over each 15-min step (LargeST convention: `resample("15T").mean()`).

| date | exp | model | train | calib | test | conformal | seed | where | MAE | CRPS | cov80 | width80 | cov90 | width90 | runtime_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

_No model runs yet._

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
