# Decisions and local setup

Date: 2026-12-04. These settle the blockers in section 6 of `01_research_and_plan.md`.

## Decisions
1. **Scope:** LargeST San Diego (SD) subset first: 716 sensors, 2017–2021, 15-min. GBA optional later.
2. **Where things run** (revised 2026-12-04, replaces the first version of this decision):
   - **All experiments run on Kaggle; none on the Mac.** The Mac builds the dataset (done, D2), prepares
     notebooks, pushes them with the kaggle CLI, downloads outputs to the SSD and updates GitHub.
   - Every notebook mounts two private Kaggle datasets: `vishalkumar5459/trafficuq-sd-data` (processed
     San Diego data) and `vishalkumar5459/trafficuq-code` (a tarball of `src/`, `scripts/`, `tests/` plus
     `GIT_COMMIT`). Each run records that commit in its `config.json` / `summary.json`.
   - **CPU notebooks (no GPU quota):** unit tests, metric checks, seasonal-naive, LightGBM-quantile,
     all conformal / recalibration methods, scoring and figures.
   - **GPU notebooks, "GPU T4 x2":** STID-quantile and Graph WaveNet-quantile, two independent runs per
     session, one per GPU (separate processes, `CUDA_VISIBLE_DEVICES=0` / `1`, separate output folders),
     via `scripts/run_parallel.py`.
   - Tooling: `kaggle/kaggle_tool.py` (data / code / push / status / fetch); notebook sources in
     `kaggle/notebooks/*.py`; every push is logged in `kaggle/push_log.tsv`.
3. **Method extension:** the graph-pooled delay-aware conformal recalibration stays as a
   tested hypothesis, compared directly against CONTINA-style per-node ACI with a dynamic
   learning rate. A negative result is reported as such.
4. **Credit:** all reused code keeps its licence header; see `CREDITS.md`.

## Local machine
- MacBook Air, Apple M2 (base, 8 cores: 4 performance + 4 efficiency), **8 GB RAM**, no CUDA
  (PyTorch MPS available).
- Everything lives on a Samsung T7 Shield SSD at `/Volumes/T7 Shield/traffic-uq/`:
  - `traffic-uq/`: this repo (github.com/pistachiokhunafa/traffic-uq; until 2026-12-07 it was the `traffic-uq/`
    folder of the `start-the-up` repo, branch `claude/jolly-euler-5o566y`)
  - `.venv/`: Python 3.11 virtual environment (uv-managed; the interpreter is under `.uv-python/`)
  - `traffic-uq/data/`: raw and processed data (git-ignored)
- The SSD is **ExFAT**: no symlinks, and macOS writes `._*` metadata files (git-ignored).
- 8 GB RAM is the main constraint versus the 15 GB cloud container assumed in the plan:
  data is loaded per year as float32, and the 716 × 35,040 × years arrays are memory-mapped
  where possible.

## Kaggle limits (checked 2026-12-04)
| Limit | Value | Source |
|---|---|---|
| Weekly GPU quota | **30 h**, resets Saturday 00:00 UTC (05:30 IST); 0 h used at time of check | `kaggle quota` on this account |
| Weekly TPU quota | 20 h (not used) | `kaggle quota` |
| GPU type | "GPU T4 x2": 2 × NVIDIA T4, ~15–16 GB each; P100 retired | Kaggle CLI help (`--accelerator NvidiaTeslaT4` = T4 x2); third-party guides |
| Quota counting on T4 x2 | **1 quota hour per session hour** (both GPUs included) | measured in K2: 48.5 min session → 0.82 h |
| Session length | 12 h per GPU/CPU session | third-party guides (Kaggle docs page is JavaScript-only and could not be read) |
| CPU session resources | 4 cores, 33.7 GB RAM, 20.9 GB free in `/kaggle/working` (output limit), large `/tmp`; Python 3.13, torch 2.11 | measured in K1 (`system_info.json`) |
| GPU session resources | 2 × Tesla T4 (15.6 GB each), 4 CPU cores, 33.7 GB RAM, 20.9 GB in `/kaggle/working`; torch 2.11+cu130 | measured in K2 |
| Reading `/kaggle/input` | slow in the K1 CPU session (~4–5 min first read); 5.9 s copy in the K2 GPU session; notebooks copy data to `/tmp` once | measured in K1, K2 |
| Concurrent sessions | **Max 2 GPU sessions at once (hard limit).** S1 and S4 (T4 x2) ran together; pushing a third is refused outright, not queued: `Kernel push error: Maximum batch GPU session count of 2 reached.` (2026-12-04 19:04 IST). CPU + GPU at once: yes (C1 alongside S4) | observed; quota is one weekly pool, so parallel sessions save wall time, not hours. Launch the next GPU session only after one ends |
| Concurrent CPU sessions | **max 5 at once** (hard limit): a 6th push is refused, `Maximum batch CPU session count of 5 reached.` (2026-12-04 20:32 IST, with C1 v2, C2, N1, C3, C4 running); CPU and GPU limits are separate | observed; CPU costs no quota |
| TPU (v5e-8, separate 20 h/week) | offered in the editor | **not used**: our code is PyTorch/CUDA; on a TPU it would fall back to CPU. Porting to torch_xla is not worth it for this study. An editor TPU session was tried on 2026-12-04 and stopped, so no results came from it |

Kaggle's own documentation (kaggle.com/docs/notebooks) renders only in a browser; the values above
should be checked against it, or against the notebook settings panel, before buying compute.

## Decision 2026-12-05: COVID months excluded from the main results
- **Main results** use test target months **Jan 2018 – Feb 2020** only (E1 split and its E3 repair runs).
  March 2020 – December 2021 (lockdown and incomplete recovery) is dropped: traffic then followed a different
  distribution, so it is not representative of normal operation.
- Dropping is done when aggregating (`aggregate_scores.py --splits E1 --exclude-months 2020-03:2021-12`). This is
  exact: every method is causal, so intervals for months before March 2020 never use later data. Per-sensor
  dispersion is per calendar year, so the main table keeps 2018 and 2019 only.
- **COVID appendix:** E2 (train 2019) and E4 (train 2017–19), tested on 2020–21, plus E1 over the full
  2018–2021, are kept as a separate "COVID shock" section: `results/tables_covid_appendix/`,
  `results/figures/covid_appendix/`. No runs were stopped; S5, S8 (incl. R20) and S9/S10 continue.
