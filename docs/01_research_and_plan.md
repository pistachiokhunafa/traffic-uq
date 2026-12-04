# Probabilistic spatio-temporal forecasting on LargeST: research findings and plan

Status: **research and plan, for review. No code has been written yet.**
Date: 2026-12-04

## 0. How this research was done, and its limits

- Sources were found with web search. Direct fetching of arxiv.org and kaggle.com is
  blocked in this cloud session, so for most papers I have read **abstracts and search
  snippets, not full texts**. GitHub READMEs (LargeST, BasicTS, MAPIE) were read in full.
- Consequence: every "nobody has done X" statement below means "I did not find it with
  repeated searches", not "it does not exist". Section 4 lists the papers whose full text
  must be checked before any novelty claim is written into a report.

## 1. What already exists

### 1.1 Dataset
| Item | What is known (source) |
|---|---|
| LargeST (Liu et al., NeurIPS 2023 D&B) | 8,600 Caltrans PeMS sensors, 2017–2021, metadata, distance-based adjacency. Paper explicitly suggests 2020–2021 (COVID) as an OOD testbed. ([paper](https://arxiv.org/abs/2306.08259), [repo](https://github.com/liuxu77/LargeST)) |
| Distribution | Kaggle `liuxu77/largest`: 5 yearly `.h5` raw flow files, 1 metadata `.csv`, 1 adjacency `.npy`. Processing: `process_ca_his.ipynb`, then `generate_data_for_training.py --dataset sd --years 2019` (supports multi-year, e.g. `2018_2019`). |
| Subsets | SD 716 nodes, GBA 2,352, GLA 3,834, CA 8,600; 15-min frequency, 35,040 steps/year (BasicTS README). |
| Licences | Data **CC BY-NC 4.0** (non-commercial; fine for a study, must be cited). Code MIT. |
| Paper's protocol | Benchmarks trained on **2019 only**; 12 baselines (HL, LSTM, DCRNN, AGCRN, STGCN, GWNet, ASTGCN, STTN, STGODE, DSTAGNN, DGCRN, D2STGNN). Point metrics only. |

### 1.2 Point forecasting under year-to-year shift (accuracy only)
- **ST-OOD** ([arXiv 2410.04740](https://arxiv.org/pdf/2410.04740)): train on one year, test same year vs next year, six urban datasets incl. PeMS flow. Point accuracy.
- **Robust Traffic Forecasting against Spatial Shift over Years** ([arXiv 2410.00373](https://arxiv.org/abs/2410.00373)): leading STGNNs degrade on new-year OOD benchmarks; plug-in fix. Point accuracy.
- **STONE** (KDD'24) and **CAN-ST** (IJCAI'25) use PeMS 2017–2021 for spatio-temporal OOD learning. Point accuracy.
- Traffic4Cast 2021 treated COVID as temporal domain shift (2019→2020), on movie-like city data, not sensor graphs.

### 1.3 Probabilistic / uncertainty traffic forecasting (mostly single-period splits)
| Work | Method | Notes |
|---|---|---|
| Quantile Graph WaveNet ([2012.05207](https://arxiv.org/abs/2012.05207)) | pinball-loss GWNet | the "quantile head" idea in the project card already exists |
| Mallick et al., IEEE T-ITS 2024 ([2204.01618](https://arxiv.org/abs/2204.01618), code DESQRUQ) | deep ensemble + simultaneous quantile regression on STGNN | strong UQ baseline |
| DeepSTUQ, Qian et al. ([2208.05875](https://arxiv.org/abs/2208.05875), TKDE 2024) | heteroscedastic heads + MC dropout + AWA + temperature scaling | |
| QuanTraffic ([2303.09273](https://arxiv.org/abs/2303.09273)) | conformalized quantile regression wrapper, per-node calibration table | notes calibration set must match test distribution |
| CONTINA ([2504.13961](https://arxiv.org/abs/2504.13961), code xiannanhuang/CONTINA) | adaptive conformal + quantile + dynamic learning rate, per region | NYC/Chicago **demand** data; explicitly targets changing environments. **Closest prior art to the online-recalibration part.** |
| SCALE, Guo et al., ICML 2026 ([2605.04957](https://arxiv.org/abs/2605.04957)) | conformal for graph-structured MTS; graph-wavelet split into global trend vs local fluctuation | addresses regime shifts that break exchangeability; traffic datasets. **Closest prior art to graph-aware conformal.** |
| Conformal Inference for Time Series over Graphs ([2510.11049](https://arxiv.org/abs/2510.11049)) | graph conformal for time series | full text not read |
| Conformalized STGCN (ICDM'25 workshop), Patil et al. 2025/2026 ([2509.12043](https://arxiv.org/abs/2509.12043), [2603.16857](https://arxiv.org/abs/2603.16857)) | ACI on GNN / ST-transformer | Ohio data |
| Measuring confidence of traffic models ([2210.16049](https://arxiv.org/abs/2210.16049)) | comparison of UQ techniques | |
| SAUC ([2409.08766](https://arxiv.org/abs/2409.08766)) | calibration for sparse ST data | accidents/crime |

### 1.4 "Do we need a GNN?"
- **SimST** (Liu et al. 2023 — same first author as LargeST, [2301.12603](https://arxiv.org/abs/2301.12603)): GNN-free spatial modules match STGNNs, up to 39× throughput.
- **STID** (CIKM'22): MLP + spatial/temporal identity embeddings, competitive with STGNNs.
- Gradient boosting: used in Traffic4Cast 2022 ([2211.00157](https://arxiv.org/abs/2211.00157)); BasicTS lists LightGBM as a generic baseline. I found **no** head-to-head of a tuned, graph-feature LightGBM vs STGNNs on *calibration*.

### 1.5 Conformal methods for drifting time series (all reusable, all well known)
Split CP / CQR (Romano 2019), ACI (Gibbs & Candès 2021), conformal PID control
(Angelopoulos et al. 2023), EnbPI (Xu & Xie 2021), SPCI (2022), NexCP weighted CP
(Barber et al. 2023), CF-RNN / CopulaCPTS for multi-horizon. MAPIE implements EnbPI and
ACI for single series (`TimeSeriesRegressor`); it is not built for 716 nodes × 12 horizons
with delayed labels, so I will re-implement ACI/PID in vectorised numpy (short, auditable)
and use MAPIE only as a correctness cross-check on a few nodes.

## 2. Gaps (as far as I could verify)

1. **Calibration has not been studied across LargeST's years.** OOD papers (1.2) measure
   MAE under year shift; UQ papers (1.3) measure coverage on within-period splits of
   PEMS0x/METR-LA/NYC. I found no work reporting how coverage of a probabilistic STGNN
   decays from 2017→2021 on LargeST, including through the 2020 break.
2. **Delayed feedback is usually ignored.** For a 60-min-ahead interval the true value is
   only known 4 steps later; online conformal papers on traffic typically update with the
   label as if it were immediate, which is optimistic. (To verify in CONTINA's text.)
3. **"Recalibrate vs retrain" is not quantified.** Practitioners need to know whether a
   cheap online recalibration keeps intervals honest for years, or whether retraining is
   needed, and how much sharpness (width) is lost by recalibrating only.
4. **Per-sensor honesty is under-reported.** Papers report average coverage; a model can hit
   90% on average while 20% of sensors sit at 70%. Per-node coverage dispersion and
   conditional coverage (rush hour vs night, congested vs free flow) are rarely shown.
5. **GNN vs GBDT on uncertainty and cost** is untested on this data.

## 3. Proposed contribution

**Core (evaluation study, low novelty risk):** a reproducible, multi-year benchmark of
*calibrated probabilistic* forecasters on LargeST-SD (then GBA), answering:
- Q1. Does a model calibrated on year *Y* stay calibrated in *Y+1…2021*? How does coverage decay per month, per sensor, per horizon, and across the 2020 break?
- Q2. Which repair is enough: static CQR, online ACI / PID (with **correct delayed feedback**), fine-tuning, or full retraining? At what cost in width and compute?
- Q3. Is the GNN worth it vs STID (no graph) and a graph-feature LightGBM, on accuracy, CRPS, calibration *and* train/inference cost?

**Method extension (moderate novelty risk, treated as a hypothesis):** *graph-pooled
delay-aware online recalibration.* Per-node ACI adapts to each sensor but is noisy;
global ACI is stable but ignores heterogeneity. Proposal: each node's miscoverage level
α_{i,h,t} is updated with a shrinkage of its own coverage error toward its neighbours'
(adjacency-weighted) and the global error, with updates applied only when the h-step label
has arrived. Expected effect: lower per-node coverage dispersion at equal mean width.
**This overlaps conceptually with CONTINA (per-region ACI) and SCALE (global vs local
decomposition).** I will compare against both ideas directly (per-node ACI with dynamic LR
≈ CONTINA; a global+local residual split ≈ SCALE's motivation) and only describe our
variant as new if (a) full-text reading confirms neither does graph-neighbour pooling of
the coverage feedback, and (b) it measurably helps. If it does not help, that is reported
as a negative result; the core study stands without it.

What I will **not** claim: a new forecasting architecture, or that quantile heads,
CQR or ACI for traffic are new — they are not.

## 4. Must-read full texts before writing any novelty claim
SCALE (2605.04957), CONTINA (2504.13961), 2510.11049, ST-OOD (2410.04740), 2410.00373,
QuanTraffic (2303.09273), LargeST paper's experimental section. These need arxiv.org access
(or you can drop the PDFs into the repo).

## 5. Implementation plan

### 5.1 Reuse (with credit, after reading the code)
| From | What | Licence |
|---|---|---|
| liuxu77/LargeST | data processing scripts, adjacency, SD/GBA subset definitions, HL baseline | MIT (data CC BY-NC 4.0) |
| nnzhan/Graph-WaveNet | GWNet model (~860 lines) | MIT |
| GestaltCogTeam/BasicTS | STID architecture, masked metrics conventions | Apache-2.0 |
| scikit-learn-contrib/MAPIE | cross-check of ACI/EnbPI on single nodes | BSD-3 |
| LightGBM | quantile objective | MIT |

Model code copied in will keep its licence header and a `CREDITS.md` entry. I will use a
small self-written training loop rather than all of BasicTS, so the study stays readable
and I control the splits (BasicTS assumes one contiguous period).

### 5.2 Written ourselves
Data loader for multi-year splits; quantile heads with non-crossing constraint (pinball
loss, 7 quantiles 0.05…0.95); graph-feature LightGBM (lags, time-of-day, day-of-week,
adjacency-weighted neighbour lags, node metadata); split CQR (global / per-node / per-horizon);
ACI and conformal PID with delayed labels; graph-pooled variant; metrics; drift experiments;
plots; report.

### 5.3 Data and splits (SD first, 716 nodes, 15-min, 12 in → 12 out; headline horizons 15/30/60 min)
- **E1 forward decay:** train 2017 (Jan–Oct), validate Nov, calibrate Dec; test every month of 2018–2021.
- **E2 COVID break:** same, trained on 2019; test 2020–2021.
- **E3 repair strategies:** for E1/E2 compare: none, static CQR, ACI, PID, graph-pooled ACI, monthly fine-tune, yearly retrain.
- **E4 more history:** train 2017–2019 vs 2019 only, test 2020–2021.
- Generalise headline findings on GBA if compute allows.
- Missing values: masked in loss and metrics (LargeST convention); report missing rate per year, since sensor outages also change over years.

### 5.4 Models
Seasonal naive (last week) + empirical quantiles; LightGBM-quantile (graph features);
STID-quantile; Graph WaveNet-quantile. Optional: small deep ensemble of the best NN.

### 5.5 Metrics and statistics
- Point (median): MAE, RMSE, MAPE (masked).
- Probabilistic: CRPS (quantile-averaged pinball), coverage and mean width of 80% and 90% intervals, interval (Winkler) score.
- Honesty: per-node coverage distribution (share of sensors >5 pp under target), conditional coverage by hour-of-day and by congestion level, monthly coverage curves.
- Cost: parameters, train time, inference time per step, on the same CPU.
- 3 seeds for NNs; moving-block bootstrap CIs over days for metric differences.

### 5.6 Compute reality
This container: 4 CPUs, 15 GB RAM, **no GPU**. SD at 15-min is small enough for STID and
LightGBM on CPU; Graph WaveNet on SD × several years × 3 seeds will be slow (estimated
hours per run, to be measured). Plan: epochs capped and logged, smaller seeds count for
GWNet if needed, and every compromise written in the report. GBA would likely need a GPU.

### 5.7 Deliverables
`traffic-uq/` package with configs, one script per experiment, tests for metrics and
conformal updates (incl. a synthetic drift test where the right answer is known),
results CSVs, figures, and a final report separating reused work from our own.

## 6. Blockers needing your decision
1. **Data access:** kaggle.com (and arxiv.org) are not reachable from this session. Options:
   allow those hosts in the environment network settings and add a Kaggle API token as a
   credential, or upload the LargeST files (SD needs the 5 yearly CA `.h5` files + metadata + adjacency).
2. **Scope:** confirm SD-first with GBA optional, CPU-only.
3. **Method extension:** keep graph-pooled recalibration as a tested hypothesis (recommended), or drop it and keep a pure evaluation study.
