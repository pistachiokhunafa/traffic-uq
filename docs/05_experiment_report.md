# Experiment report: probabilistic traffic forecasting on San Diego, 2017 – Feb 2020

*Informal working report, 6 Dec 2026. Everything we tried is in here, good or bad. Numbers come from
`results/tables/`; run-by-run details are in `docs/EXPERIMENT_LOG.md`.*

---

## 0. TL;DR

- **Task:** forecast traffic flow at 716 freeway sensors 15 min to 3 h ahead, with 90% prediction intervals that
  really cover 90% of the time.
- **Setup:** train on 2017, test on January 2018 – February 2020 without ever touching the model again.
- **Best forecaster:** all three good models averaged: GWNet + seasonal inputs, STID + seasonal inputs and
  LightGBM (section 5.1b). **Best single model:** STID with the seasonal inputs (3 h error 16.6, level with
  GWNet + seasonal at 16.75, and about 40% cheaper).
  - 3 h-ahead median error: **15.97**. Plain GWNet: 21.9; last-week baseline: 23.7.
  - 3 h interval score: **98.1**. Plain GWNet: 127.9.
- **Biggest win:** the seasonal inputs, i.e. giving the neural nets yesterday's and last week's traffic around each
  forecast time, plus holiday flags. This cut the 3 h error by 23% for GWNet and 24% for STID. Everything else is
  small next to this.
- **Best calibration method: quantile tracking**, for every model and every horizon. Coverage is exactly 90% and
  intervals are the narrowest.
- **Significance:** a day-block bootstrap (5.8) confirms nearly every difference; quantile tracking's gain is
  real for every model and horizon. STID + seas vs GWNet + seas is within training noise: call them tied.
- **Disappointing methods:**
  - ACI-style methods (including our graph-pooled ACI) hit 90% coverage but with intervals so wide that they
    score *worse* than doing nothing.
  - Split conformal (CQR) slowly goes stale.
- **Drift:**
  - Plain GWNet gets worse every year (3 h error 20.6 → 23.0 → 23.2).
  - Retraining once a year fixes part of it; **fine-tuning every month fixes more** (GWNet 3 h error 18.6–18.9
    every year, vs 21.4–21.6 with yearly retraining).
  - The seasonal-input models barely drift (GWNet + seas 16.5 → 17.0 → 16.9) and still beat every updated plain
    model. Fine-tuning them monthly too (STID + seas, seed 0) gives only a small extra gain: 3 h error −1.9%
    (16.61 → 16.30), interval score unchanged at 3 h (5.7b).
- **Everything planned is scored**, all neural models with 3 seeds.

---

## 1. Data

- **Source:** LargeST benchmark (Liu et al. 2023), San Diego subset.
  - 716 freeway sensors (PeMS District 11), 5-min flow aggregated to **15-min steps**.
  - Period used here: **1 Jan 2017 – 29 Feb 2020**.
- **Missing values:** 1.4–2.7% per year. Missing targets are skipped in scoring; missing inputs are filled with 0
  (after scaling) plus a "missing" flag.
- **Road graph:** LargeST's adjacency, 17,319 weighted directed links, about 24 neighbours per sensor.
  - The weights come from road distance with a Gaussian kernel and a cut-off.
  - GWNet also learns its own extra adjacency from node embeddings.
- **"Stable" sensors:** under 5% missing every year. We report all sensors; the stable subset gives the same
  ranking, so the conclusions don't depend on bad sensors (section 5.5).
- **Time index:** checked to be a regular 15-min grid with no gaps. That matters because the seasonal inputs use
  index arithmetic (−96 steps = 1 day, −672 = 1 week).

## 2. Splits

Main split (we called it **E1**):

| part | period | used for |
|---|---|---|
| train | Jan – Oct 2017 | fitting the models |
| validation | Nov 2017 | early stopping, tuning the conformal methods' step sizes / weights, combination weights |
| calibration | Dec 2017 | split conformal's offsets; warm start for the online methods |
| test | Jan 2018 – Feb 2020 (26 months) | everything reported |

- No tuning ever sees the test period.
- All online calibration methods only use targets observed *before* each forecast, so scoring is a fair replay of
  live operation.

Extra splits for the "keep the model fresh" experiment:

| split | what |
|---|---|
| R18 | retrain on 2018 (same Jan–Oct / Nov / Dec layout), test 2019 |
| retrain on 2019 | test Jan – Feb 2020 |
| monthly fine-tune | start from the 2017 model, fine-tune every month on the latest months (cap 27 months) |

## 3. Forecasting models

Every model outputs **7 quantiles**: 5, 10, 25, 50, 75, 90 and 95%.
- Point forecast = the 50% quantile.
- 90% interval = 5–95%; 80% interval = 10–90%.
- Forecast steps 1–12 (15 min – 3 h); we report 1, 2, 4 and 12 (15, 30, 60 and 180 min).

| model | inputs | details |
|---|---|---|
| **Seasonal-naive** | the flow exactly 1 week earlier | quantiles = training residual quantiles per sensor. The "is anything better than last week?" baseline. |
| **LightGBM-quantile** | last 3 h of flow; graph neighbour averages; flow yesterday, 1 week and 2 weeks ago at the target time; time of day, day of week, holiday; sensor info (id, freeway, lanes, direction, location) | one model per horizon × quantile; lr 0.08, 127 leaves, min 200 per leaf, early stopping 30 rounds; 1 seed |
| **GWNet-quantile** | last 3 h of flow + time of day + day of week | Graph WaveNet (road graph + learned graph, dilated temporal convolutions); LargeST settings; pinball loss on 7 quantiles |
| **STID-quantile** | the same | no graph convolution; learns an embedding per sensor, time of day and day of week; much cheaper |
| **GWNet / STID + seasonal inputs** | everything above + the seasonal block below | 19 input channels instead of 3 |
| **Combination** | GWNet + seasonal and LightGBM | quantile averaging `w·q_GWNet + (1−w)·q_LGBM`; one `w` per horizon picked on validation |

**Neural training:**
- Adam with pinball loss, mixed precision (AMP); max 50 epochs, early stopping with patience 10 on validation
  pinball.
- Seeds 0–2. Plain GWNet and STID have 3 seeds; GWNet + seasonal has 2 scored.
- AMP made GWNet **2.3× faster** (454 s vs 1,066 s in a 2-epoch timing test) with no change in accuracy.

### 3.1 The seasonal inputs (our addition)

The idea came from noticing that LightGBM beat the neural nets at long horizons. Its feature importance shows why
(`results/lgbm_E1_feature_gain.csv`, share of total gain):

| feature group | 15 min | 30 min | 1 h | 3 h |
|---|---|---|---|---|
| recent flow (last 3 h) | 78.9% | 45.6% | 7.1% | 1.8% |
| yesterday / last week / 2 weeks at target time | 13.7% | 45.6% | 83.4% | **89.3%** |
| calendar | 2.9% | 3.7% | 3.9% | 3.4% |
| sensor info | 4.4% | 4.9% | 5.6% | 5.3% |
| **graph neighbours** | 0.1% | 0.1% | 0.1% | **0.2%** |

So beyond 30 minutes, LightGBM basically forecasts "what happened at this time yesterday or last week", and the
graph adds nothing. GWNet and STID could not do this: they only see the last 3 hours.

**What we added.** For each forecast step t+k (k = 1…12), the input slot k gets:

- **yesterday** at t+k−1 day, at −30, −15, 0, +15 and +30 min (5 values);
- **last week** at t+k−7 days, at the same 5 offsets (5 values);
- **missing flags** for recent / yesterday / last week;
- **holiday flags** for the target day, yesterday's day and last week's day;
- plus the original 3 channels (last 3 h of flow, time of day, day of week).

Total: 19 channels.

- **Holidays:** US federal holidays plus the day after Thanksgiving, Christmas Eve and New Year's Eve, 13 days a
  year. For 2018 that's 1 Jan, 15 Jan, 19 Feb, 28 May, 4 Jul, 3 Sep, 8 Oct, 12 Nov, 22 Nov, 23 Nov, 24 Dec,
  25 Dec and 31 Dec. About 3.5% of target times fall on a holiday.
- **No look-ahead:** the newest value used is the one at t+12−96+2 = t−82 steps, far in the past.
- **STID:** we added a separate embedding layer for the extra channels.

**Checking we didn't mess it up (F1).** `scripts/check_seasonal_inputs.py` recomputes every channel independently
from timestamps (not index arithmetic) for 366 forecast times. These include random ones plus edge cases: the
first weeks of 2017, holidays, daylight-saving days and year ends.
- **v1:** found nothing wrong in the values, but the check itself was incomplete.
- **v2:** the "yesterday was a holiday" flag was wrong on 1 Jan 2017, because holidays before the data start
  weren't computed.
- **Fix and v3:** after fixing that, **all 19 channels match exactly**.

Unit tests also cover no look-ahead and the channel layout.

**How informative is each input on its own** (MAE of just copying it as the forecast, test period)?

| copy as forecast | 15 min | 1 h | 3 h |
|---|---|---|---|
| last observed value | 18.3 | 43.3 | 106.7 |
| yesterday, same time | 39.3 | 39.6 | 39.0 |
| yesterday, mean of ±30 min | 38.5 | 38.9 | 38.1 |
| last week, same time | 24.0 | 23.8 | 23.5 |
| last week, mean of ±30 min | 23.4 | 23.3 | 22.8 |

- Last week is far better than yesterday: weekday vs weekend patterns matter.
- Averaging ±30 min helps a little.
- After about 20 minutes, "last week" beats "last value".

## 4. Calibration (conformal) methods

The models' own quantiles are not perfectly calibrated, so we tested ways of correcting the interval online, per
sensor and per horizon. Feedback is **delayed**: a 3 h forecast's hit or miss is only known 3 h later, and the
methods respect that.

| method | what it does |
|---|---|
| **raw** (uncalibrated) | the model's own 5–95% quantiles |
| **split CQR, global** | one offset for all sensors, learned on December 2017, then fixed |
| **split CQR, per sensor** | one offset per sensor, learned on December, then fixed |
| **ACI, global** | adaptive conformal inference: one shared miscoverage level, nudged after every observed hit or miss |
| **ACI, per sensor** | the same, separately for each sensor |
| **ACI per sensor, immediate feedback** | *cheating* version that pretends the answer is known at once; only to measure how much delay costs |
| **graph-pooled ACI** (ours) | per-sensor ACI where the feedback mixes the sensor's own error, its road-graph neighbours' errors and the network-wide error; the mixing weights are tuned on validation |
| **DtACI** | ACI run with several learning rates, weighted by recent performance |
| **quantile tracking** | update each interval endpoint directly with an online quantile step (the step size is tuned on validation, relative to the sensor's scale) |

- Intervals are clipped to [0, the sensor's training maximum].
- **Scores:**
  - Coverage, target 0.90.
  - Width.
  - **Winkler / interval score:** width + (2/α) × how far the truth falls outside. Lower is better, and it
    punishes both too-wide and too-narrow intervals.
  - Also MAE, RMSE and CRPS (approximated from the 7 quantiles).
- We also ran everything at **80%** (α = 0.2); section 5.6.
- All methods are implemented in `src/trafficuq/conformal.py` and unit-tested.

## 5. Results

### 5.1 Point accuracy (median forecast)

![models by horizon](../results/figures/fig_models_by_horizon.png)

MAE (in LargeST flow units, lower is better), mean over seeds:

| model | 15 min | 30 min | 1 h | 3 h |
|---|---|---|---|---|
| **GWNet + STID (seasonal) & LightGBM** (3-model combination) | **11.54** | **12.63** | **13.76** | **15.97** |
| GWNet + seasonal & LightGBM | 11.66 | 12.89 | 14.07 | 16.30 |
| STID + seasonal & LightGBM | 11.69 | 12.82 | 14.05 | 16.27 |
| **STID + seasonal inputs** (best single model) | 11.80 | 12.91 | 14.17 | 16.60 |
| GWNet + seasonal inputs | 11.86 | 13.05 | 14.29 | 16.75 |
| LightGBM | 12.57 | 14.22 | 15.82 | 17.93 |
| GWNet | 12.68 | 14.43 | 16.65 | 21.89 |
| STID | 12.77 | 14.45 | 16.56 | 21.97 |
| Seasonal-naive | 23.69 | 23.69 | 23.69 | 23.69 |

RMSE at 3 h:

| GWNet + seas & LGBM | STID + seas | GWNet + seas | LightGBM | GWNet | STID | seasonal-naive |
|---|---|---|---|---|---|---|
| 28.0 | 28.1 | 28.6 | 31.5 | 35.2 | 36.1 | 45.1 |

CRPS at 3 h:

| GWNet + seas & LGBM | STID + seas | GWNet + seas | LightGBM | GWNet | STID | seasonal-naive |
|---|---|---|---|---|---|---|
| 9.82 | 10.03 | 10.13 | 10.97 | 13.31 | 13.34 | 15.90 |

Observations:
- **Plain GWNet and STID are almost identical.** The graph convolution buys nothing over STID's sensor
  embeddings, which matches LightGBM's 0.1% graph importance.
- **Plain neural nets beat LightGBM only at 15 min.** From 30 min on, LightGBM wins, and by a lot at 3 h
  (17.9 vs 21.9).
- **The seasonal inputs flip that.** GWNet's error drops by 6% at 15 min, 14% at 1 h and **23% at 3 h**, and it
  now beats LightGBM at every horizon.
- **Combining with LightGBM adds another 2–3%.**
  - The validation month chose GWNet weights of 0.7 / 0.8 / 0.7 / 0.6 (seed 0) and 0.6 / 0.7 / 0.7 / 0.6
    (seed 1) for 15 min / 30 min / 1 h / 3 h.
  - Validation pinball at 3 h: 5.64 combined vs 5.95 GWNet + seas alone vs 6.31 LightGBM alone.
  - The gain is small because both models now carry the same seasonal information.
- **Everything beats the last-week baseline** comfortably, even at 3 h.
- **STID + seasonal inputs is the best single model**, slightly ahead of GWNet + seasonal at every horizon
  (3 h: 16.60 vs 16.75), at about 60% of the training time and without any graph convolution. The seasonal inputs
  cut STID's 3 h error by 24% (22.0 → 16.6). With the plain inputs too, GWNet and STID were tied: the graph
  doesn't help either way.
- Combinations are covered in 5.1b.
- **Seed spread at 3 h (MAE standard deviation):**
  - GWNet 0.78. One seed trained the full 50 epochs, the others stopped earlier, so it's sensitive to training
    length.
  - STID 0.06; GWNet + seas 0.09 (3 seeds; 16.84 / 16.75 / 16.65); STID + seas 0.27 (3 seeds); combination 0.02.

### 5.1b Combining models

All combinations average the models' quantiles, with one weight per horizon chosen on the November validation
month (pinball loss). The 3-model version first averages GWNet + seas and STID + seas (same seed), then averages
that with LightGBM. 3 seeds each, except GWNet + seas & LightGBM (2 seeds).

| 3 h ahead | MAE | CRPS | raw 90% cov | interval score raw | after QT | seed std (QT) |
|---|---|---|---|---|---|---|
| **GWNet + STID (seas) & LightGBM** | **15.97** | **9.61** | 0.909 | **99.1** | **98.1** | 0.26 |
| STID + seas & LightGBM | 16.27 | 9.81 | 0.904 | 101.2 | 99.9 | 0.61 |
| GWNet + seas & LightGBM | 16.30 | 9.82 | 0.905 | 101.2 | 100.3 | 0.16 |
| STID + seas alone | 16.60 | 10.03 | 0.889 | 103.9 | 102.5 | 0.75 |
| GWNet + seas alone | 16.75 | 10.13 | 0.886 | 104.6 | 103.4 | 0.48 |

Interval score after QT at 15 min / 30 min / 1 h: 67.0 / 75.0 / 83.2 for the 3-model combination (GWNet + seas &
LightGBM: 67.8 / 76.3 / 84.8).

- **Weights chosen:** GWNet vs STID about 50/50 (STID slightly more at 3 h, 0.3–0.4 GWNet). The two-network
  average then gets 80–90% vs 10–20% for LightGBM. STID + seas & LightGBM: 70–80% STID.
- **The 3-model combination is the best forecaster overall**, and significantly better than both 2-model
  combinations (bootstrap, 5.8): 3 h MAE −0.32 and interval score −2.3 vs GWNet + seas & LightGBM.
  Averaging two different networks helps more than adding LightGBM, because their errors are less alike.
- **STID + seas & LightGBM ties with GWNet + seas & LightGBM** (no significant difference). Since STID is cheaper,
  it's the better 2-model choice.
- Uncalibrated coverage of the combinations is already 0.90–0.91, so calibration adds only about 1%; quantile
  tracking is still the best method for every combination. Sensors more than 5 points under target at 3 h, raw:
  1.7% / 5.0% (2018 / 2019) for the 3-model combination; 0.3% / 0.4% after QT.
- Graph-pooled ACI: −1.1% vs per-sensor ACI for STID + seas & LightGBM (significant), but +0.4% (barely
  significant, worse) for the 3-model combination.

### 5.2 Calibration methods

![methods at 3 h](../results/figures/fig_methods_h12.png)

90% interval, **3 h ahead**: interval score (coverage).

| method | GWNet+seas & LGBM | STID + seas | GWNet + seas | LightGBM | GWNet | STID | seasonal-naive |
|---|---|---|---|---|---|---|---|
| raw | 101.2 (0.905) | 103.9 (0.889) | 104.7 (0.886) | 115.9 (0.881) | 139.0 (0.859) | 138.9 (0.877) | 193.3 (0.879) |
| split CQR global | 101.6 (0.919) | 104.2 (0.919) | 104.8 (0.916) | 116.3 (0.922) | 137.0 (0.900) | 138.1 (0.901) | 193.6 (0.924) |
| split CQR per sensor | 107.1 (0.918) | 109.2 (0.919) | 110.0 (0.916) | 121.8 (0.920) | 137.5 (0.900) | 139.9 (0.900) | 196.9 (0.922) |
| ACI global | 100.9 (0.899) | 103.5 (0.899) | 104.2 (0.899) | 115.6 (0.899) | 136.5 (0.900) | 138.0 (0.900) | 182.3 (0.899) |
| ACI per sensor | 115.4 (0.899) | 117.2 (0.899) | 118.8 (0.899) | 128.1 (0.899) | 143.7 (0.899) | 145.1 (0.899) | 187.6 (0.899) |
| graph-pooled ACI | 114.1 (0.899) | 115.9 (0.899) | 122.3 (0.899) | 126.9 (0.899) | 143.0 (0.899) | 144.6 (0.899) | 186.9 (0.899) |
| DtACI | 112.8 (0.878) | 114.6 (0.880) | 116.5 (0.881) | 124.3 (0.877) | 140.6 (0.879) | 141.6 (0.878) | 183.2 (0.865) |
| **quantile tracking** | **100.3 (0.899)** | **102.5 (0.899)** | **103.4 (0.899)** | **113.5 (0.899)** | **127.9 (0.899)** | **129.8 (0.899)** | **178.1 (0.899)** |

Same thing, 15 min ahead (interval score):

| method | GWNet+seas & LGBM | STID + seas | GWNet + seas | LightGBM | GWNet | STID |
|---|---|---|---|---|---|---|
| raw | 68.1 | 69.1 | 69.1 | 74.7 | 73.8 | 74.6 |
| split CQR per sensor | 73.6 | 74.6 | 74.5 | 80.0 | 79.1 | 79.8 |
| ACI global | 68.0 | 69.0 | 69.0 | 74.5 | 73.7 | 74.5 |
| ACI per sensor | 81.8 | 82.6 | 82.6 | 88.0 | 87.0 | 87.7 |
| graph-pooled ACI | 81.2 | 82.1 | 82.2 | 87.5 | 86.5 | 87.2 |
| DtACI | 73.7 | 74.6 | 74.6 | 79.9 | 79.0 | 79.6 |
| **quantile tracking** | **67.8** | **68.7** | **68.7** | **74.2** | **73.2** | **73.9** |

What we learned, good and bad:

1. **Quantile tracking wins everywhere.** It is the best method for every model at every horizon. It hits 0.899
   coverage with the narrowest intervals.
   - Gain over raw at 3 h: 8.0% for GWNet, 6.6% for STID, 7.9% for seasonal-naive, 2.0% for LightGBM, 1.3% for
     STID + seas, 1.2% for GWNet + seas, 0.9% for the combination.
2. **The better the model, the less calibration matters.** The combination is already at 0.905 raw coverage at
   3 h, and calibration only shaves off about 1%. Calibration is a big deal for the weaker plain neural nets,
   which under-cover (0.859 for GWNet at 3 h).
3. **Per-sensor ACI is bad.** It always reaches 0.899 coverage, but intervals are 8–11% wider than quantile
   tracking, and it scores **worse than doing nothing** for every model except seasonal-naive. Each sensor's
   miscoverage level jumps around too much on its own.
4. **Our graph-pooled ACI: mostly a flop.**
   - Pooling the feedback with neighbours helps per-sensor ACI a little for most models at 3 h: −1.1% for the
     combination, −1.1% for STID + seas, −1.0% for LightGBM, −0.5% for GWNet, −0.4% for STID.
   - It makes it **3% worse for GWNet + seas** (122.3 vs 118.8).
   - It's still far behind quantile tracking and even behind raw.
   - The bootstrap (5.8) says the small gains and the 3% loss are both real, not noise.
   - Honest conclusion: sharing coverage errors across the road graph does not fix ACI's basic problem.
5. **Global ACI is surprisingly good on the average score.** It is roughly as good as raw/QT on average
   (e.g. 104.2 vs 103.4 for GWNet + seas). But it doesn't fix individual sensors: 12–15% of sensors stay more
   than 5 points under target for plain GWNet (5.2).
6. **DtACI under-covers at 3 h** (0.865–0.881), and is worse than raw in score.
7. **Split CQR over-covers for the good models** (0.916–0.922 instead of 0.90), so intervals are too wide. It also
   goes stale over time (5.4). The December calibration month is apparently not representative of the rest of
   the year.
8. **Delay matters.** If feedback came immediately (impossible in reality), per-sensor ACI at 3 h would look
   about 3–5% better:
   - GWNet 137.0 vs 143.7.
   - GWNet + seas 115.1 vs 118.8; STID + seas 113.5 vs 117.2.
   - LightGBM 123.5 vs 128.1.
   - Seasonal-naive 8% better.

   Papers that ignore the delay overstate ACI.

### 5.3 Per-sensor coverage: are some sensors badly served?

Share of sensors whose 90% interval at 3 h covers less than 85%, i.e. more than 5 points under target:

| method | GWNet 2018 / 2019 | STID | LightGBM | GWNet + seas | STID + seas | combination | seasonal-naive |
|---|---|---|---|---|---|---|---|
| raw | **20.6% / 32.9%** | 11.7 / 22.3 | 6.2 / 12.6 | 7.6 / 12.6 | 5.4 / 10.8 | 1.7 / 4.3 | 8.0 / 15.4 |
| split CQR per sensor | 5.9 / 13.3 | 6.3 / 13.6 | 2.8 / 4.2 | 1.2 / 2.4 | 1.5 / 3.6 | 1.4 / 2.9 | 3.5 / 6.2 |
| split CQR global | 9.5 / 15.6 | 8.6 / 16.5 | 2.0 / 3.8 | 1.7 / 2.9 | 1.9 / 4.9 | 0.7 / 2.2 | 3.0 / 5.3 |
| ACI global | 12.5 / 15.1 | 10.3 / 14.8 | 4.2 / 7.7 | 4.2 / 6.1 | 4.9 / 7.2 | 2.0 / 5.1 | 7.3 / 9.4 |
| ACI per sensor | 0.3 / 0.5 | 0.3 / 0.5 | 0.3 / 0.6 | 0.3 / 0.6 | 0.3 / 0.4 | 0.3 / 0.6 | 0.6 / 0.8 |
| graph-pooled ACI | 0.5 / 0.7 | 0.4 / 0.7 | 0.3 / 0.6 | 0.5 / 0.9 | 0.3 / 0.4 | 0.3 / 0.6 | 0.6 / 0.8 |
| DtACI | 1.4 / 1.3 | 1.0 / 1.2 | 1.4 / 2.1 | 0.6 / 1.4 | 0.7 / 0.8 | 0.6 / 1.3 | 6.6 / 7.7 |
| **quantile tracking** | **0.3 / 0.4** | 0.3 / 0.4 | 0.3 / 0.4 | 0.3 / 0.6 | 0.3 / 0.4 | 0.3 / 0.6 | 0.3 / 0.6 |

- **Uncalibrated plain GWNet is unfair across sensors:** a third of sensors under-covered by 2019.
- **The seasonal inputs** cut that to 13% (GWNet) and 11% (STID); the combination to 4%.
- **Per-sensor online methods** (ACI, QT) fix nearly every sensor. Global methods don't.
- **Quantile tracking** gets both: the best average score *and* almost no badly served sensors.

### 5.4 Drift over time (models never retrained)

3 h ahead, by test year (mean over seeds):

| model | MAE 2018 | MAE 2019 | MAE Jan–Feb 2020 | raw cov 2018 → 2019 → 2020 | QT score 2018 → 2019 → 2020 | split CQR (per sensor) score 2018 → 2020 |
|---|---|---|---|---|---|---|
| GWNet | 20.6 | 23.0 | 23.2 | 0.874 → 0.846 → 0.845 | 120.8 → 133.8 → 135.7 | 126.2 → 152.6 |
| STID | 20.8 | 22.8 | 23.8 | 0.891 → 0.866 → 0.855 | 123.3 → 134.5 → 140.4 | 129.3 → 156.5 |
| LightGBM | 17.5 | 18.2 | 18.9 | 0.885 → 0.878 → 0.873 | 111.6 → 114.4 → 120.3 | 116.3 → 135.6 |
| **GWNet + seas** | 16.5 | 17.0 | 16.9 | 0.889 → 0.883 → 0.887 | 101.2 → 105.2 → 105.9 | 104.2 → 120.2 |
| **STID + seas** | 16.2 | 17.0 | 16.7 | 0.895 → 0.884 → 0.890 | 99.6 → 105.0 → 105.0 | 102.9 → 118.6 |
| **combination** | 16.0 | 16.5 | 16.5 | 0.907 → 0.902 → 0.906 | 98.7 → 101.6 → 102.8 | 101.9 → 117.2 |
| seasonal-naive | 23.1 | 24.3 | 23.7 | 0.887 → 0.871 → 0.871 | 175.2 → 180.3 → 182.4 | 190.1 → 203.9 |

- **Plain neural nets drift:** error up 11–14% and raw coverage down 3 points in two years.
- **Models with seasonal inputs hardly drift.** Their inputs automatically follow whatever traffic did yesterday
  and last week.
- **Split CQR decays badly:** its score worsens 15–21% from 2018 to 2020 for every learned model. Quantile tracking
  holds up much better (+4–12%). A fixed offset learned once in December goes stale; an online method keeps up.

### 5.5 All sensors vs stable sensors

3 h, interval score with quantile tracking, all sensors / stable sensors:

| GWNet | STID | LightGBM | GWNet + seas | STID + seas | combination |
|---|---|---|---|---|---|
| 127.9 / 124.5 | 129.8 / 126.9 | 113.5 / 112.8 | 103.4 / 102.8 | 102.5 / 101.4 | 100.3 / 99.7 |

- Same ranking on both. Sensors with patchy data hurt the plain neural nets most.

### 5.6 80% intervals (α = 0.2)

The same story at 80%, 3 h interval score:

| method | GWNet+seas & LGBM | STID + seas | GWNet + seas | LightGBM | GWNet | STID |
|---|---|---|---|---|---|---|
| raw | 79.6 | 81.3 | 82.1 | 90.0 | 107.9 | 108.1 |
| split CQR per sensor | 85.4 | 86.7 | 87.6 | 95.8 | 110.0 | 111.1 |
| ACI per sensor | 93.0 | 94.2 | 95.4 | 102.4 | 116.7 | 117.6 |
| graph-pooled ACI | 93.9 | 96.5 | 96.7 | 102.1 | 117.7 | 117.5 |
| **quantile tracking** | **79.3** | **80.7** | **81.6** | **88.7** | **103.1** | **104.0** |

- Raw 80% coverage at 3 h: 0.801 for the combination, 0.784 for STID + seas, 0.778 for GWNet + seas, 0.767 for LightGBM, 0.750 for
  GWNet.
- Graph pooling is slightly *worse* than plain per-sensor ACI here for most models.

### 5.7 Keeping the model fresh: yearly retraining vs monthly fine-tuning

![repair strategies](../results/figures/fig_repair_by_year.png)

Seed 0, 3 h ahead. Three ways of running a plain (no seasonal inputs) model:
- **never updated:** trained on 2017 only;
- **yearly retrain:** each year's model retrained from scratch on the previous year only;
- **monthly fine-tune:** start from the 2017 model; at the start of every month, fine-tune it on the most recent
  months (up to 27).

| GWNet | 2018 | 2019 | Jan–Feb 2020 |
|---|---|---|---|
| MAE, never updated | 21.4 | 23.9 | 24.3 |
| MAE, yearly retrain | 21.4 | 21.6 | 19.4 |
| MAE, **monthly fine-tune** | **18.6** | **18.9** | **18.6** |
| QT score, never updated | 124.2 | 137.8 | 139.2 |
| QT score, yearly retrain | 124.2 | 124.9 | 116.7 |
| QT score, **monthly fine-tune** | **111.6** | **113.1** | **113.4** |
| raw coverage, never updated / yearly / monthly | 0.87 / 0.87 / 0.89 | 0.84 / 0.88 / 0.89 | 0.84 / 0.90 / 0.90 |

| STID | 2018 | 2019 | Jan–Feb 2020 |
|---|---|---|---|
| MAE, never updated | 20.8 | 22.9 | 23.8 |
| MAE, yearly retrain | 20.8 | 21.5 | 20.1 |
| MAE, **monthly fine-tune** | **18.3** | **18.7** | **18.5** |
| QT score, never updated | 124.4 | 136.2 | 142.0 |
| QT score, yearly retrain | 124.4 | 127.0 | 121.5 |
| QT score, **monthly fine-tune** | **113.2** | **115.6** | **114.4** |

Whole test period (3 h, seed 0): MAE never updated 22.8 (GWNet) / 22.0 (STID); yearly retrain 21.4 / 21.1;
monthly fine-tune **18.7 / 18.5**. Interval score with QT: 131.6 / 131.1 → 124.0 / 125.4 → **112.4 / 114.4**.

- **Monthly fine-tuning is clearly the best repair:** 16–18% lower 3 h error than never updating over the whole test period, and it even
  helps in 2018, where yearly retraining can't do anything yet (there's no new year of data). Fresh months
  carry more than a fresh year.
- **Yearly retraining** removes the drift but only gets back to the 2018 level.
- **Updating fixes coverage too:** the fine-tuned models' raw 90% coverage is 0.89–0.90 every year, vs
  0.84 for the never-updated GWNet by 2019.
- **Calibration and updating add up:** QT on top of fine-tuning is better than either alone.
- **But the seasonal-input models, never updated, are still better than any updated plain model** (3 h error
  16.2–17.0 vs 18.3–18.9 for fine-tuning). Better inputs beat more retraining. Fine-tuning the seasonal-input
  models too is covered in 5.7b.
- The STID yearly retrain for Jan–Feb 2020 uses a model trained on 2019.

### 5.7b Monthly fine-tuning of a seasonal-input model (STID + seas, seed 0)

Same procedure as above: start from the 2017 model, 25 monthly fine-tunes (5 epochs, learning rate × 0.1). It
took **12 minutes** on one T4 (S14). Compared with the same seed never updated; bootstrap 95% intervals as in 5.8.

| | 15 min | 1 h | 3 h |
|---|---|---|---|
| MAE, never updated | 11.74 | 14.12 | 16.61 |
| MAE, **monthly fine-tune** | **11.58** | **13.89** | **16.30** |
| difference (95% CI) | −1.4% [−0.20, −0.14] sig. | −1.6% [−0.32, −0.12] sig. | −1.9% [−0.54, −0.05] sig. |
| interval score after QT, never updated | 68.5 | 85.6 | 102.5 |
| interval score after QT, **monthly fine-tune** | **67.3** | **84.6** | 103.9 |
| difference (95% CI) | −1.8% [−1.39, −1.06] sig. | −1.2% [−1.74, −0.17] sig. | **+1.4%** [−1.46, +4.76] n.s. |

By year, 3 h:

| | 2018 | 2019 | Jan–Feb 2020 |
|---|---|---|---|
| MAE never updated / fine-tuned | 16.2 / 16.1 | 17.0 / 16.6 | 16.6 / 15.8 |
| QT score never updated / fine-tuned | 99.6 / 102.1 | 105.1 / 106.1 | 104.6 / 102.1 |
| raw 90% coverage never updated / fine-tuned | 0.894 / 0.884 | 0.884 / 0.883 | 0.889 / 0.889 |
| sensors > 5 pts under target, raw | 5.1% / **1.6%** | 10.6% / **2.9%** | |

What it shows:
- **Fine-tuning still helps the point forecast**, significantly at every horizon, and more as time goes on
  (2020: −5%). But the gain is ~2%, vs 16–18% for the plain models: the seasonal inputs already absorb most of
  the drift.
- **Intervals at 3 h don't improve:** after QT they are slightly worse (not significant), mainly because 2018
  got worse (fine-tuning on single months seems to make the 3 h intervals a bit noisier early on). At 15 min and
  1 h they improve (−1.2 to −1.8%, significant).
- **Per-sensor fairness improves a lot before calibration:** badly under-covered sensors drop from 5–11% to
  2–3%. After QT both are under 1%, so it doesn't matter once calibrated.
- One seed only; GWNet + seas fine-tuning needs ~50 min of GPU and waits for the quota reset (Sat 12 Dec).
- Takeaway: with good inputs and quantile tracking, monthly fine-tuning is a cheap but small extra (~2% on
  MAE), not a must.

### 5.8 Are the differences real? Day-block bootstrap

How sure are we about the differences above? We resampled whole **test days** (790 of them, Jan 2018 – Feb
2020) with replacement, 1,000 times (seed 0), and recomputed each **paired** difference on the same drawn days.
Neural models use the seed-averaged daily value. Difference = A − B (negative = A better); "sig." = the 95%
interval excludes 0. Full table: `results/tables/bootstrap_ci.csv`. (Per-day scores came from a re-scoring run,
B1–B3, whose overall averages match the main tables to within 0.002.)

**Quantile tracking vs uncalibrated** (interval score, % change, 95% CI in score points):

| model | 15 min | 1 h | 3 h |
|---|---|---|---|
| GWNet | −0.8% [−0.63, −0.55] | −2.7% [−2.86, −2.60] | −8.0% [−11.6, −10.5] |
| STID | −0.9% [−0.71, −0.60] | −2.5% [−2.68, −2.43] | −6.6% [−9.8, −8.5] |
| GWNet + seas | −0.6% [−0.47, −0.40] | −0.7% [−0.67, −0.57] | −1.2% [−1.53, −1.02] |
| STID + seas | −0.6% [−0.45, −0.36] | −0.7% [−0.70, −0.54] | −1.3% [−1.73, −1.10] |
| LightGBM | −0.7% [−0.61, −0.49] | −1.3% [−1.55, −1.11] | −2.0% [−3.14, −1.69] |
| combination | −0.5% [−0.40, −0.32] | −0.5% [−0.48, −0.40] | −0.9% [−1.04, −0.73] |
| seasonal-naive | −24.2% | −15.7% | −7.9% |

All 21 significant: quantile tracking helps every model at every horizon, even where the gain is under 1%.

**Graph-pooled ACI vs per-sensor ACI, 3 h:**

| model | difference | 95% CI | sig. |
|---|---|---|---|
| GWNet | −0.5% (−0.71) | [−1.14, −0.23] | yes |
| STID | −0.4% (−0.51) | [−0.93, −0.03] | yes (barely) |
| GWNet + seas | **+3.0% (+3.56)** | [+2.83, +4.34] | yes, **worse** |
| STID + seas | −1.1% (−1.33) | [−1.70, −0.90] | yes |
| LightGBM | −1.0% (−1.22) | [−1.65, −0.77] | yes |
| combination | −1.1% (−1.30) | [−1.67, −0.89] | yes |
| seasonal-naive | −0.3% (−0.64) | [−1.12, −0.17] | yes |

So graph pooling gives a **real but small** improvement (0.3–1.1%) for 6 of 7 models, and a real 3%
*deterioration* for GWNet + seas. Either way it stays far behind quantile tracking.

**Model vs model, 3 h:**

| comparison | MAE | interval score after QT | interval score uncalibrated |
|---|---|---|---|
| STID + seas − GWNet + seas | −0.15 (−0.9%) [−0.27, −0.04] sig. | −0.91 (−0.9%) [−1.70, −0.13] sig. | −0.78 (−0.7%) [−1.67, +0.12] **not sig.** |
| combination − GWNet + seas | −0.45 (−2.7%) [−0.54, −0.36] sig. | −3.06 (−3.0%) [−3.67, −2.41] sig. | −3.44 (−3.3%) [−4.14, −2.68] sig. |
| GWNet + seas − LightGBM | −1.18 (−6.6%) [−1.46, −0.92] sig. | −10.1 (−8.9%) [−13.0, −7.7] sig. | −11.2 (−9.7%) [−14.7, −8.3] sig. |
| STID + seas & LGBM − STID + seas | −0.33 (−2.0%) [−0.39, −0.27] sig. | −2.56 (−2.5%) [−3.04, −2.14] sig. | −2.65 (−2.6%) [−3.24, −2.17] sig. |
| STID + seas & LGBM − GWNet + seas & LGBM | −0.02 (−0.1%) [−0.10, +0.05] n.s. | −0.40 (−0.4%) [−1.11, +0.21] n.s. | +0.01 (0.0%) [−0.73, +0.69] n.s. |
| 3-model − GWNet + seas & LGBM | −0.32 (−2.0%) [−0.39, −0.26] sig. | −2.26 (−2.2%) [−2.89, −1.71] sig. | −2.13 (−2.1%) [−2.79, −1.55] sig. |
| 3-model − STID + seas & LGBM | −0.30 (−1.8%) [−0.34, −0.27] sig. | −1.85 (−1.9%) [−2.07, −1.65] sig. | −2.14 (−2.1%) [−2.38, −1.90] sig. |

**Split CQR vs quantile tracking, 3 h:** split CQR is significantly worse for every model, by 6.4–7.8% (10.6% for
seasonal-naive); all intervals far from 0.

Caveats, so these aren't over-read:
- The intervals cover **test-period variability only**, for these trained models. They don't include training
  randomness. That matters for **STID + seas vs GWNet + seas**: the difference (0.15 MAE) is about the size of
  the seed spread (STID + seas seed std 0.27, GWNet + seas 0.09). So "STID + seas is better" holds for these
  seeds but is not a robust ranking; call them tied.
- Resampling single days ignores correlation between neighbouring days (weekly patterns, multi-day events), so
  the intervals are probably somewhat too narrow. Differences with intervals far from 0 (quantile tracking at
  1 h and 3 h, combination vs GWNet + seas, GWNet + seas vs LightGBM, split CQR vs QT) are safe; borderline
  ones (STID graph pooling, STID + seas vs GWNet + seas) are not.

**Robustness: whole weeks instead of single days.** Resampling single days ignores correlation between
neighbouring days. Re-running the bootstrap with whole Monday–Sunday weeks as the unit (113 weeks,
`results/tables/bootstrap_ci_week.csv`) makes the intervals typically 14% wider. 69 of 77 comparisons stay
significant (72 with days). The three that drop out are exactly the borderline ones: graph-pooled ACI for STID
and for the 3-model combination, and STID + seas vs GWNet + seas after QT. All main conclusions hold.

### 5.9 Holidays and time of day

**Holidays.** Test days split into 29 holiday days (the 13 flagged days a year), 49 "echo" days (a normal day
whose yesterday or same weekday last week was a holiday, so the seasonal inputs carry holiday traffic into it)
and 712 normal days. 3 h ahead (`results/tables/holiday_effect.csv`):

| model | MAE normal / echo / holiday | 90% coverage after QT normal / echo / holiday |
|---|---|---|
| 3-model combination | 15.2 / 21.4 / 27.0 | 0.900 / 0.894 / 0.886 |
| STID + seas | 15.7 / 22.1 / 29.5 | 0.901 / 0.891 / 0.864 |
| GWNet + seas | 15.8 / 24.5 / 26.6 | 0.901 / 0.882 / 0.871 |
| LightGBM | 16.6 / 25.6 / 37.7 | 0.902 / 0.869 / 0.873 |
| GWNet (plain) | 21.5 / 23.4 / 29.4 | 0.901 / 0.898 / 0.859 |
| STID (plain) | 21.1 / 23.3 / 42.3 | 0.902 / 0.910 / 0.813 |
| STID + seas, monthly fine-tune | 15.0 / 21.5 / **38.8** | 0.903 / 0.897 / 0.796 |
| seasonal-naive | 20.4 / 48.2 / 64.3 | 0.910 / 0.835 / 0.737 |

- **Every model is much worse on holidays:** 3 h error up 40–100% vs normal days. Intervals under-cover there
  (0.80–0.89 after QT), because an online method can't adapt within a single unusual day.
- **The holiday flags help, but not enough:** on holidays STID + seas beats plain STID by 30% (42.3 → 29.5),
  GWNet + seas beats GWNet by 10%. But holidays are still the weakest spot. With only ~13 holidays in the 2017
  training year, the models see too few examples.
- **"Echo" days are a side effect of the seasonal inputs:** the day after a holiday, or a week after it, the
  inputs show holiday traffic. GWNet + seas is then *worse* than plain GWNet (24.5 vs 23.4), even though the
  inputs also carry a flag saying "yesterday / last week was a holiday". The seasonal-naive baseline shows the
  raw problem (48.2 vs 20.4). The combination softens it (21.4).
- **Monthly fine-tuning forgets holidays:** the fine-tuned STID + seas is the best model on normal days (15.0),
  but on holidays it's far worse than the never-updated one (38.8 vs 29.5), with 0.80 coverage. Each month's
  fine-tune sees almost no holidays, so the model gradually unlearns them. This explains why fine-tuning didn't
  improve the 3 h intervals (5.7b).

**Time of day** (`results/figures/fig_hourly_coverage.png`, `results/tables/hourly_calibration.csv`; only runs
whose test stops at Feb 2020: STID + seas, its combinations, the fine-tunes).

![by hour](../results/figures/fig_hourly_coverage.png)

- Interval width follows traffic (narrow at night, widest in the evening peak), as it should.
- **Quantile tracking gets 90% on average, but not at every hour.** For the 3-model combination it covers
  0.87–0.88 between 1 and 5 am and 0.90–0.91 in the day. It tracks one correction per sensor, not per hour, and
  the uncalibrated combination over-covers at night (0.92), so the correction that is right for the day is too
  tight for the night. For STID + seas the night dip is in the raw model too (0.86 at 4 am).
- **Split CQR over-covers at night** (up to 0.94) and is closer to 0.90 in the day.
- Easy next step: run quantile tracking separately for a few hour-of-day bands; the code is the same, the state
  is just kept per band.

## 6. Things we tried / built that are not results

- **Mixed precision (AMP):** 2.3× faster, the same accuracy. Used for all neural runs.
- **Training lengths:**

  | model | epochs | time |
  |---|---|---|
  | GWNet | 42–50 | about 3 h |
  | STID | 32–40 | about 0.5 h |
  | GWNet + seasonal | 50, best at 48: **still improving at the cap** | about 3 h |
  | STID + seasonal | 41–50 | about 1.6–1.9 h |

  So GWNet + seasonal is probably slightly under-trained, and could get a bit better with more epochs.
- **Predict-only mode** for neural nets and LightGBM: reload a saved model and only produce predictions. Built
  after a run lost its predictions.
- **Combination script** (`scripts/combine_runs.py`): handles models split over several run folders. Generic, so
  STID + seas was combined the same way (M3), and nested for the 3-model combination (M4).
- **Bootstrap scripts:** `scripts/score_daily.py` (per-day sums; same tuning code as the main scoring) and
  `scripts/bootstrap_ci.py` (paired day-block bootstrap); re-scoring took about 40 CPU-minutes for 17 runs.
- **Trim script** (`scripts/trim_run_test.py`): cuts a run's test predictions to a date range, used to shrink
  the re-uploads (section 9).
- **Tests:** unit tests for metrics, conformal methods, splits, holiday list and seasonal-input layout. Smoke
  tests on Kaggle for every pipeline step (6 rounds of CPU test sessions before the real runs).

## 7. Compute

- Everything ran on Kaggle (T4 GPUs and CPU sessions); the Mac only pushed code and downloaded small result files.
- About **46 GPU hours** over two weekly quotas; the quota is now almost empty until Sat 12 Dec.
- CPU sessions handled LightGBM, scoring, feature checks and the combination (M1: 1.6 h).

## 8. What didn't go well (the honest list)

- **The graph adds almost nothing**, at least here:
  - GWNet with a graph ≈ STID without one.
  - LightGBM gives the graph 0.1% importance.
  - Our graph-pooled ACI gives at most 1% (statistically real, practically small) and sometimes hurts (3%).
  - The original hypothesis ("the road graph helps calibration") is **not supported**.
- **ACI-family methods disappointed** across the board.
- **Split CQR over-covers at first and decays over time.**
- **LightGBM has only 1 seed**, so there's no spread estimate for it or for the combination's LightGBM half.
- **Hyperparameters were not tuned.** GWNet and STID use their published / LargeST settings.
- **Holidays** only cover 13 days a year. No events, school holidays or weather.
- **CRPS from 7 quantiles is a rough approximation.** The interval score is the main probabilistic metric.
- **One city, one dataset.**
- **Novelty claim on graph-pooled ACI:** we only read abstracts of the closest papers (SCALE, CONTINA). Given the
  weak result it may not matter, but it needs checking before writing anything formal.

## 9. Kaggle problems and what's still missing

| what happened | effect |
|---|---|
| GPU sessions sat in the T4×2 queue for 4.7 h | asking for a P100 made Kaggle fall back to a single T4 that started at once; used that afterwards |
| Max 2 GPU sessions at a time (queued ones count too) | a 3rd push was refused; runs had to be serialised |
| **S12 filled the 20.9 GB output disk** | the 3 STID + seas runs finished, but GWNet + seas seed 2 lost its test predictions. Rule now: max 3 runs with predictions per session |
| **S9's report step crashed** after all runs had finished (KeyError in the summary printout) | fixed in code; the runs themselves (STID yearly retrain, monthly fine-tunes) were fine |
| **Kaggle does not let a notebook read the outputs of a session that ended in error** (found with a diagnostic session, X1) | S9 and S12 both ended in "error", so their outputs could be downloaded but not used by the next notebook. T2 (scoring retrain and fine-tunes) failed at once |
| Fix: downloaded the stuck runs (about 24 GB), trimmed the test predictions to the study period, re-uploaded them as two private datasets (7.6 + 9.2 GB) | T2b, N7c and S13b then ran fine. Two internet outages on the Mac side broke the first download and upload attempts; the scripts now wait for the connection and retry |

Status now: **everything is scored.** GWNet + seasonal seed 2 was re-predicted from its saved model (S13b, 8 min
on GPU) and scored (N7d); it agrees with the other two seeds.

## 10. Where this leaves us

- For a forecaster that has to run untouched for two years, the recipe that worked here is: give the network
  **last week's and yesterday's traffic around the target time**, average two different networks (GWNet and
  STID) with a little LightGBM, and wrap it in **per-sensor quantile tracking**.
- That gives 90% coverage for essentially every sensor, the narrowest intervals, and almost no drift.
- STID with the seasonal inputs is the best single model and cheaper than GWNet, so the graph convolution is
  not needed for this.
- If a plain model has to be used, **fine-tune it every month**; that beats yearly retraining clearly.
- The road graph, fancier ACI variants and yearly retraining all helped less than that, or not at all.
- **Open next steps:**
  - Monthly fine-tuning of GWNet + seas (STID + seas done: small gain, 5.7b), and more seeds.
  - Quantile tracking per hour-of-day band (fixes the night under-coverage, 5.9).
  - More holiday training data or a holiday-specific correction; fine-tuning that keeps old holidays (5.9).
  - Train GWNet + seas longer than 50 epochs.
  - Optionally cross-check our conformal code against MAPIE.
