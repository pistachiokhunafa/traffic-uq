# Decisions and local setup

Date: 2026-12-04. These settle the blockers in section 6 of `01_research_and_plan.md`.

## Decisions
1. **Scope:** LargeST San Diego (SD) subset first: 716 sensors, 2017–2021, 15-min. GBA optional later.
2. **Where things run:**
   - Data preparation, seasonal-naive, LightGBM-quantile, STID-quantile, all conformal
     methods and the analysis run locally on the Mac (below).
   - Graph WaveNet-quantile trains on a free Kaggle GPU notebook (`notebooks/kaggle_gwnet.ipynb`,
     to be prepared); its predictions come back to the Mac for conformal calibration and analysis.
3. **Method extension:** the graph-pooled delay-aware conformal recalibration stays as a
   tested hypothesis, compared directly against CONTINA-style per-node ACI with a dynamic
   learning rate. A negative result is reported as such.
4. **Credit:** all reused code keeps its licence header; see `CREDITS.md`.

## Local machine
- MacBook Air, Apple M2 (base, 8 cores: 4 performance + 4 efficiency), **8 GB RAM**, no CUDA
  (PyTorch MPS available).
- Everything lives on a Samsung T7 Shield SSD at `/Volumes/T7 Shield/traffic-uq/`:
  - `start-the-up/`: this repo
  - `.venv/`: Python 3.11 virtual environment (uv-managed; the interpreter is under `.uv-python/`)
  - `start-the-up/traffic-uq/data/`: raw and processed data (git-ignored)
- The SSD is **ExFAT**: no symlinks, and macOS writes `._*` metadata files (git-ignored).
- 8 GB RAM is the main constraint versus the 15 GB cloud container assumed in the plan:
  data is loaded per year as float32, and the 716 × 35,040 × years arrays are memory-mapped
  where possible.
