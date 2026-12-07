# Do Traffic Forecast Intervals Stay Honest?

**A multi-year study of calibrated probabilistic traffic forecasting on LargeST San Diego**

Vishal Kumar · Indian Institute of Technology Delhi · December 2026

📄 **Paper:** [`reports/paper/paper.pdf`](reports/paper/paper.pdf)

---

## The question

Traffic forecasts increasingly come with prediction intervals ("between 820 and 1,040 vehicles, 90% confident").
An interval is only useful if it is **honest**: a 90% interval should contain the truth 90% of the time. A
deployed forecaster also has to stay honest for **years** while traffic changes.

We train forecasters on 2017 data from 716 San Diego freeway sensors
([LargeST](https://github.com/liuxu77/LargeST)), use them untouched from January 2018 to February 2020, and ask:

1. Do the intervals stay calibrated, by horizon, by sensor, by hour and on holidays?
2. Which repair keeps them honest most cheaply: conformal correction (with realistic delayed feedback), monthly
   fine-tuning, or yearly retraining?
3. Does the road graph help?

## Main results

Test January 2018 – February 2020, 3 hours ahead; lower is better.

| Model | MAE | 90% interval score (quantile tracking) |
|---|---|---|
| Seasonal-naive (last week) | 23.69 | 178.1 |
| GWNet (Graph WaveNet) | 21.89 | 127.9 |
| STID | 21.97 | 129.8 |
| LightGBM | 17.93 | 113.5 |
| GWNet + seasonal inputs | 16.75 | 103.4 |
| STID + seasonal inputs | 16.60 | 102.5 |
| **3-model combination** | **15.97** | **98.1** |

- **Seasonal inputs matter most.** Giving the networks yesterday's and last week's traffic around each forecast
  time (plus holiday flags) cuts the 3-hour error by about 25% and removes most drift.
- **Quantile tracking is the best calibration method** for every model and horizon: 90% coverage, the narrowest
  intervals, under 1% of sensors badly served. ACI-type methods reach 90% but with intervals wider than doing
  nothing; split conformal goes stale; ignoring the feedback delay overstates ACI by 3–5%.
- **The road graph adds little.** GWNet ≈ STID, and our graph-pooled ACI gains at most about 1%.
- All reported findings hold under a week-block bootstrap (69 of 77 comparisons significant).

## Repository layout

```
traffic-uq/
├── README.md               this file
├── CREDITS.md              reused code and data, with licences
├── reports/
│   ├── paper/              final paper (paper.tex, paper.pdf)
│   ├── notes/              explainer notes: the maths, and the four models
│   └── archive/            earlier status report (4 Dec 2026)
├── docs/                   research log and planning documents (see below)
├── src/trafficuq/          library: data loading, metrics, conformal methods, models
├── scripts/                training, scoring, analysis and figure scripts
├── kaggle/                 Kaggle tooling, notebook sources and pushed kernels
├── tests/                  unit tests
└── results/                result tables, figures and small run outputs
    ├── tables/             main results (test Jan 2018 – Feb 2020)
    ├── tables_covid_appendix/
    ├── figures/
    ├── data_inspection/
    └── kaggle_runs/        per-run configs, logs and summaries
```

### Documents (`docs/`)

| File | What it is |
|---|---|
| `01_research_and_plan.md` | literature review, gaps and the original plan |
| `02_decisions_and_setup.md` | decisions taken (scope, COVID exclusion, all runs on Kaggle) and Kaggle limits |
| `03_gpu_schedule.md` | GPU schedule and timing measurements |
| `04_final_report.md` | markdown draft of the results (superseded by the paper) |
| `05_experiment_report.md` | informal report of everything tried, good and bad |
| `EXPERIMENT_LOG.md` | dated log of every run, newest first |
| `STATUS.md` | running status notes |

### Code

| Path | Purpose |
|---|---|
| `src/trafficuq/data.py` | load the processed San Diego data, multi-year splits (E1, E2, E4, retrain splits) |
| `src/trafficuq/aggregate.py` | 5-min → 15-min aggregation matching LargeST |
| `src/trafficuq/losses.py`, `metrics.py` | masked pinball loss; point and probabilistic metrics |
| `src/trafficuq/conformal.py` | split CQR, ACI, graph-pooled ACI, DtACI, quantile tracking, all with delayed feedback |
| `src/trafficuq/models/gwnet.py`, `stid.py` | quantile Graph WaveNet and STID (adapted, see `CREDITS.md`) |
| `scripts/download_largest.sh`, `inspect_raw.py`, `build_sd_dataset.py` | get and prepare the data |
| `scripts/train_nn.py`, `finetune_nn.py`, `run_parallel.py` | train neural models (incl. seasonal inputs), fine-tune, run one job per GPU |
| `scripts/seasonal_naive.py`, `lgbm_quantile.py`, `combine_runs.py` | baselines and model combination |
| `scripts/score_conformal.py`, `score_daily.py`, `aggregate_scores.py` | calibrate and score runs, build tables |
| `scripts/bootstrap_ci.py`, `holiday_hour_analysis.py`, `report_figures.py` | statistics, breakdowns and paper figures |
| `scripts/check_seasonal_inputs.py` | independent check that seasonal inputs have no look-ahead |
| `kaggle/kaggle_tool.py` | upload private datasets, build and push notebooks, fetch outputs |

## Reproducing

1. **Data.** Create a Kaggle API token (`~/.kaggle/kaggle.json`), then, from `traffic-uq/`:
   ```bash
   scripts/download_largest.sh                     # LargeST into data/raw/largest (about 37 GB)
   python -I scripts/build_sd_dataset.py data/raw/largest data/processed/sd
   ```
   `data/` is git-ignored.
2. **Environment and tests.** `pip install -r requirements.txt`, then `pytest tests/`
3. **Runs.** All experiments ran on Kaggle (T4 GPUs and CPU sessions, about 46 GPU hours). `kaggle/kaggle_tool.py`
   uploads the data and code as private datasets and pushes the session notebooks listed in `kaggle/sessions.json`;
   each run records the git commit it used. Single runs can also be started directly, e.g.
   `python scripts/train_nn.py --model gwnet --inputs seasonal --data data/processed/sd --split E1 --seed 0 --epochs 50 --patience 10 --amp --out runs/gwnet_seas_E1_s0`
   (the settings used in the study).
4. **Tables and figures** from downloaded run folders:
   ```bash
   python scripts/aggregate_scores.py --in <run dirs> --out results/tables --exclude-months 2020-03:2021-12
   python scripts/bootstrap_ci.py --in <run dirs> --out results/tables/bootstrap_ci.csv
   python scripts/report_figures.py --tables results/tables --out results/figures
   ```
5. **Paper.** `cd reports/paper && latexmk -pdf paper.tex`

## Licence, data and credits

- **Code:** [MIT License](LICENSE), © 2026 Vishal Kumar. Files adapted from other projects keep their own licences
  (Graph WaveNet: MIT; STID via BasicTS: Apache-2.0), stated in their headers and in [`CREDITS.md`](CREDITS.md).
- **Data:** [LargeST](https://github.com/liuxu77/LargeST) (Liu et al., NeurIPS 2023), **CC BY-NC 4.0**. The data are
  not redistributed here; download them with `scripts/download_largest.sh`.
- Implementation and writing were assisted by an AI coding assistant (Claude, Anthropic).

## Citation

```bibtex
@techreport{kumar2026trafficintervals,
  title       = {Do Traffic Forecast Intervals Stay Honest? A Multi-Year Study of Calibrated
                 Probabilistic Traffic Forecasting on LargeST San Diego},
  author      = {Kumar, Vishal},
  institution = {Indian Institute of Technology Delhi},
  year        = {2026},
  url         = {https://github.com/pistachiokhunafa/traffic-uq}
}
```
