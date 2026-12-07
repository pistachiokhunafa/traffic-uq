# Calibrated probabilistic traffic forecasting over several years: LargeST San Diego, 2017–2021

**Superseded draft (2026-12-06).** The final version is the paper, `reports/paper/paper.pdf`; numbers here that
differed from `results/tables/` were corrected on 2026-12-07; where they differ, the paper is authoritative. All numbers come from `results/tables/` (main) and
`results/tables_covid_appendix/`; every run is listed in `docs/EXPERIMENT_LOG.md`.

## Summary

We forecast traffic flow at 716 San Diego freeway sensors 15 minutes to 3 hours ahead, with 90% prediction
intervals. Models are trained on one year and tested on the following years, as a deployed system would be.
Six findings, all on the main test period (January 2018 – February 2020, COVID months excluded):

1. **Seasonal inputs matter most.** The neural models (GWNet, STID) see only the last 3 hours. Adding
   yesterday's and last week's flow (±30 min around each forecast step) and holiday flags cuts their 3 h error by
   about a quarter (MAE 21.9 → 16.75 for GWNet, 22.0 → 16.6 for STID). They then beat a strong LightGBM baseline at every horizon.
2. **Quantile tracking is the best calibration method** for every model and horizon. It keeps 90% coverage with
   the narrowest intervals, improving the 3 h interval score by up to 8% over the uncalibrated model.
3. **Calibration helps less for better models.** For GWNet with seasonal inputs, quantile tracking improves the
   3 h interval score by 1% (8% for the original GWNet), because the model is already better calibrated.
4. **Graph-pooled ACI** (our pooling of coverage errors over neighbouring sensors) improves per-sensor ACI by
   at most about 1% at 3 h, and is 3% worse for GWNet + seasonal inputs. ACI-type methods reach 90% coverage but with
   intervals so wide that they score worse than the uncalibrated model.
5. **Averaging GWNet + seasonal, STID + seasonal and LightGBM is best overall** (3 h MAE 15.97, interval
   score 98.1), significantly better than any 2-model combination (about 2%) and 5% better than GWNet +
   seasonal alone.
6. **Without updates, forecasts drift.** GWNet's 3 h error grows from 21.4 (2018) to 23.9 (2019). Retraining once
   a year restores it (21.6), and retraining and calibration add up. The seasonal inputs give a larger gain than
   retraining.

## 1. Data and setup

- **Data:** LargeST (Liu et al., NeurIPS 2023 Datasets & Benchmarks), San Diego subset: 716 sensors, 2017–2021,
  aggregated to 15-minute steps (175,296 steps). Missing values: 1.4–2.7% per year in 2017–2019, 4–6% in 2020–21.
  Road-network adjacency from LargeST (17,319 weighted directed links, about 24 neighbours per sensor).
- **Task:** from the forecast time, predict 12 steps (15 min to 3 h) for every sensor; reported horizons 15, 30,
  60 and 180 min. Seven quantiles (5%–95%); the 90% interval is the 5%–95% quantile pair.
- **Splits** (per experiment: train Jan–Oct, validation November, calibration December):

  | split | train | test | use |
  |---|---|---|---|
  | E1 | 2017 | 2018 – Feb 2020 (main), 2018–2021 (appendix) | main results |
  | E2 | 2019 | 2020–2021 | COVID appendix |
  | E4 | 2017 – Oct 2019 | 2020–2021 | COVID appendix (more history) |
  | R18, R20 | 2018, 2020 | 2019, 2021 | yearly retrain |

- **COVID exclusion** (decision of 2026-12-05): March 2020 – December 2021 follows a different distribution
  (lockdown, partial recovery), so main results stop at February 2020. Dropping these months afterwards is exact,
  because every method only uses data from before each forecast.

## 2. Models

| model | inputs | notes |
|---|---|---|
| Seasonal-naive | flow one week earlier at the target time | quantiles from training residuals |
| LightGBM-quantile | last 3 h, neighbour averages (graph), yesterday, 1 and 2 weeks ago, calendar, sensor info | one model per horizon and quantile |
| GWNet-quantile | last 3 h, time of day, day of week; graph convolution (road graph + learned graph) | LargeST settings, 50 epochs max |
| STID-quantile | the same, no graph (learned sensor embeddings) | |
| GWNet / STID + seasonal inputs | + yesterday and last week, ±30 min around each forecast step; missing-data flags; holiday flags (13 days a year) | 19 input channels; verified against an independent recomputation |

Neural models use a pinball (quantile) loss, mixed precision, early stopping on validation; 2–3 seeds each.
LightGBM's own feature importance shows why it did well before the seasonal inputs were added: beyond 30 minutes,
83–89% of its gain comes from yesterday/last week, and only 0.1% from the graph features
(`results/lgbm_E1_feature_gain.csv`).

## 3. Calibration methods

All methods correct the model's 90% interval, sensor by sensor, using only information available at forecast
time. Feedback is **delayed**: whether a 3 h forecast was right is only known 3 h later.

| method | idea |
|---|---|
| uncalibrated | the model's 5% and 95% quantiles |
| split CQR (per sensor) | widen or narrow by a fixed amount learned on the December calibration month |
| ACI (per sensor) | adaptive conformal inference: adjust the miscoverage level after each observed miss or hit |
| graph-pooled ACI | ACI where each sensor's coverage error is mixed with its neighbours' and the network's (weights tuned on validation) |
| DtACI | ACI with several learning rates, CONTINA-style |
| quantile tracking | track the interval endpoints directly with an online quantile update (step size tuned on validation) |

Scoring: coverage, interval width and the Winkler (interval) score, which charges the width plus a penalty for
every miss (lower is better). Intervals are clipped to [0, the sensor's training maximum].

## 4. Results (main: E1, test January 2018 – February 2020)

### 4.1 Models

![models by horizon](../results/figures/fig_models_by_horizon.png)

| model | MAE 15 min / 1 h / 3 h | 90% interval score after quantile tracking | raw 90% coverage at 3 h |
|---|---|---|---|
| GWNet + seasonal inputs (3 seeds) | 11.9 / 14.3 / 16.75 | 68.7 / 86.3 / 103.4 | 0.886 |
| STID + seasonal inputs (3 seeds) | 11.8 / 14.2 / 16.6 | 68.7 / 85.7 / 102.5 | 0.889 |
| LightGBM (1 seed) | 12.6 / 15.8 / 17.9 | 74.2 / 96.0 / 113.5 | 0.881 |
| GWNet (3 seeds) | 12.7 / 16.7 / 21.9 | 73.2 / 98.1 / 127.9 | 0.859 |
| STID (3 seeds) | 12.8 / 16.6 / 22.0 | 73.9 / 98.0 / 129.8 | 0.877 |
| Seasonal-naive | 23.7 at every horizon | 146.6 / 163.1 / 178.1 | 0.879 |
| GWNet + seasonal combined with LightGBM (2 seeds) | 11.7 / 14.1 / 16.3 | 67.8 / 84.8 / 100.3 | 0.905 |
| STID + seasonal combined with LightGBM (3 seeds) | 11.7 / 14.1 / 16.3 | 68.1 / 84.8 / 99.9 | 0.904 |
| **GWNet + STID (seasonal) & LightGBM** (3 seeds) | **11.5 / 13.8 / 16.0** | **67.0 / 83.2 / 98.1** | 0.909 |

STID + seasonal inputs is the best single model, slightly ahead of GWNet + seasonal inputs at every horizon, at
about 60% of the training time and without graph convolution.

**Combination.** Averaging the quantiles of GWNet + seasonal inputs and LightGBM, with one weight per horizon chosen
on the validation month (GWNet weight 0.6–0.8), gives the best results overall: 1–3% better than GWNet + seasonal
inputs alone (3 h MAE 16.3 vs 16.75; interval score after quantile tracking 100.3 vs 103.4), and the uncalibrated
combination already covers 90.5% at 3 h. The gain is small because both models now use the same seasonal
information. Averaging the two networks (GWNet and STID, about 50/50) before adding LightGBM (10–20%) gives the
best forecaster; STID + seasonal with LightGBM ties with GWNet + seasonal with LightGBM.

### 4.2 Calibration methods

![methods at 3 h](../results/figures/fig_methods_h12.png)

90% interval score at 3 h (coverage in brackets where not 0.90):

| method | GWNet + seasonal & LightGBM | GWNet + seasonal | LightGBM | GWNet | STID |
|---|---|---|---|---|---|
| uncalibrated | 101.2 (0.905) | 104.7 (0.886) | 115.9 (0.881) | 139.0 (0.859) | 138.9 (0.877) |
| split CQR (per sensor) | 107.1 (0.918) | 110.0 (0.916) | 121.8 (0.920) | 137.5 (0.900) | 139.9 (0.900) |
| ACI (per sensor) | 115.4 | 118.8 | 128.1 | 143.7 | 145.1 |
| graph-pooled ACI | 114.1 | 122.3 | 126.9 | 143.0 | 144.6 |
| DtACI | 112.8 (0.878) | 116.5 (0.881) | 124.3 (0.877) | 140.6 (0.879) | 141.6 (0.878) |
| **quantile tracking** | **100.3** | **103.4** | **113.5** | **127.9** | **129.8** |

- Sensors more than 5 points under the 90% target at 3 h, uncalibrated GWNet: 20% in 2018, 37% in 2019; with
  seasonal inputs 8% and 13%; after quantile tracking under 1% for every model.
- Assuming feedback arrives at once (not deployable) would make per-sensor ACI look 3–5% better at 3 h than
  it really is (about 15% during COVID).

**Uncertainty.** A paired day-block bootstrap over the 790 test days (1,000 resamples) finds quantile tracking
better than the uncalibrated model for every model and horizon (all 95% intervals exclude 0). Graph-pooled ACI
beats per-sensor ACI by 0.3–1.1% for six models and is 3% worse for GWNet + seasonal inputs, both significant.
The combination beats GWNet + seasonal inputs (3 h interval score −3.0%, 95% CI [−3.7, −2.4]). STID vs GWNet with
seasonal inputs differ by less than their seed spread and are treated as tied. Intervals cover test-period
variability only and ignore day-to-day correlation, so they are probably somewhat narrow
(`results/tables/bootstrap_ci.csv`).

Resampling whole weeks instead of days widens the intervals by about 14%; 69 of 77 comparisons stay significant
(72 with days), and only the three borderline ones change (`results/tables/bootstrap_ci_week.csv`).

**Holidays and time of day.** All models are 37–127% worse on the 29 test holidays (3 h), and calibrated
intervals under-cover there (0.81–0.89). The holiday flags reduce the holiday error of STID by 30% but do not close
the gap. Days just after a holiday ("echo" days) carry holiday traffic into the seasonal inputs and are a new weak
spot. Monthly fine-tuning unlearns holidays (STID + seasonal: 38.8 vs 29.5 holiday MAE). Quantile tracking reaches
90% on average but 0.87–0.88 at night for the best model, because it keeps one correction per sensor, not per
hour (`results/figures/fig_hourly_coverage.png`).

### 4.3 Keeping the model up to date

![repair strategies](../results/figures/fig_repair_by_year.png)

GWNet seed 0, 3 h ahead:

| | 2018 | 2019 | Jan–Feb 2020 |
|---|---|---|---|
| MAE, never updated | 21.4 | 23.9 | 24.3 |
| MAE, yearly retrain | 21.4 | 21.6 | 19.4 |
| MAE, monthly fine-tune | 18.6 | 18.9 | 18.6 |
| interval score (quantile tracking), never updated | 124.2 | 137.8 | 139.2 |
| interval score (quantile tracking), yearly retrain | 124.2 | 124.9 | 116.7 |
| interval score (quantile tracking), monthly fine-tune | 111.6 | 113.1 | 113.4 |

Monthly fine-tuning beats yearly retraining clearly (STID likewise: 3 h MAE 18.5 vs 21.1 over the test period), but never-updated seasonal-input models remain better than any updated plain model. Fine-tuning STID + seasonal inputs monthly as well (seed 0) gives a small, significant point-forecast gain (3 h MAE 16.61 → 16.30, −1.9%; bootstrap 95% CI [−0.54, −0.05]) and better intervals at 15 min and 1 h (−1.2 to −1.8%), but no improvement in the 3 h interval score after quantile tracking (+1.4%, not significant).

## 5. COVID appendix (tests on March 2020 – 2021)

- The lockdown broke the uncalibrated neural models: GWNet's 90% interval covered 71% at 3 h in 2020.
- The online methods restored 90% coverage; split CQR, calibrated once in December 2019, left 85–89% of sensors (44–61% in 2021) for the neural models
  more than 5 points under target.
- LightGBM, which sees last week's traffic, was far more robust: 3 h MAE 17.0 vs 30.4 for GWNet trained on
  2017–2019 (E4). More history (E4 vs E2) helped the neural models only slightly (3 h interval score after
  quantile tracking 168 vs 179).

Tables: `results/tables_covid_appendix/`; figures: `results/figures/covid_appendix/`.

## 6. Limitations

- One region (San Diego, 716 sensors) and one data source.
- LightGBM has one seed. The seasonal-input GWNet hit the 50-epoch cap while still improving, so it is probably
  slightly under-trained.
- GWNet and STID hyperparameters follow their papers and LargeST; they were not tuned here.
- The 7-quantile CRPS is an approximation; the interval score at 90% is the main probabilistic metric.
- Holiday flags use US federal holidays plus three extra days; other special days (events, school holidays) are
  not marked.
- The literature search (`01_research_and_plan.md`) read abstracts for most papers; novelty claims about
  graph-pooled ACI need a full-text check of SCALE and CONTINA before publication.

## 7. Reproducibility and compute

- Code: `src/trafficuq/` (data, metrics, conformal methods, models), `scripts/` (training, scoring, aggregation,
  figures). All runs on Kaggle (T4 GPUs, CPU sessions); the Mac only pushed notebooks and fetched small result
  files. About 46 GPU hours in total over two Kaggle quota weeks.
- Tests: unit tests for metrics, conformal methods, data splits, no-look-ahead of the seasonal inputs; Kaggle
  smoke tests for every pipeline step.
- Reused work is credited in `CREDITS.md` (LargeST data and adjacency, GWNet, STID, LightGBM, the conformal
  methods' papers).
