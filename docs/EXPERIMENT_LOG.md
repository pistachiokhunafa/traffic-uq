# Experiment log

Newest entry at the top. Experiment IDs follow `01_research_and_plan.md` §5.3:
D = data steps, E1 forward decay, E2 COVID break, E3 repair strategies, E4 more history.

---

## 2026-12-04 · D1 · Download and inspect LargeST raw data (in progress)
- **Ran:** `scripts/download_largest.sh` (Kaggle `liuxu77/largest`), then `scripts/inspect_raw.py` on 2017.
  No model, no seed.
- **Where:** Mac (M2, 8 GB). **Time:** about 2.7 min per 7.2 GB yearly file to download; about 1 min
  to inspect one year, reading only the San Diego columns.
- **Files:** `ca_his_raw_{2017..2021}.h5` (7.23 GB each; 2020 is 7.25 GB, a leap year),
  `ca_meta.csv` (8,600 sensors), `ca_rn_adj.npy` (8600×8600 float64, 0.59 GB).
- **Key numbers (2017, San Diego = District 11, 716 sensors):**
  - Raw data is **5-min**, not 15-min: 105,120 rows, 2017-01-01 00:00 → 2017-12-31 23:55, no gaps in the index.
    Stored as a pandas fixed-format frame (`t/block0_values`, float64), columns in `ca_meta.csv` order.
  - Missing: 2.7% of San Diego values are NaN; 11 sensors are entirely NaN, 16 sensors >50% NaN, 36 >10%.
    Monthly NaN rate falls from 4.9% (Jan) to 1.7% (Dec). 12 timestamps are NaN for every sensor.
  - Values are integer vehicle counts per 5 min, 0 to 999; median 222, 99th percentile 726. 0.15% are exact zeros.
    175 values equal 999 (14 sensors), which looks like a cap; to check.
  - Adjacency (San Diego block): 17,319 directed off-diagonal edges, median out-degree 20, asymmetric
    (7,422 one-way pairs), weights 0.01–1, self-loops = 1. 7 weakly connected components (one of 704
    nodes); 8 sensors have no outgoing edges. 11 edges leave the district (dropped by the subset).
- **Learned:**
  - LargeST's own pipeline (`data/ca/process_ca_his.ipynb`) builds 15-min data with
    `resample('15T').mean().round(0)` and then **`fillna(0)`**, so missing and true-zero flow become the same.
    We will keep an explicit missing mask instead, and mask both in loss and metrics.
  - Their `generate_data_for_training.py` uses `DataFrame.append` (removed in pandas 2) and a 60/20/20
    split of one contiguous period, so we write our own multi-year loader as planned.
  - A full year (7.2 GB float64) will not fit in 8 GB RAM; read the San Diego slice with h5py (~0.3 GB as float32).

## 2026-12-04 · D0 · Local setup
- **Ran:** cloned `start-the-up` (branch `claude/jolly-euler-5o566y`) to the T7 Shield SSD; created
  Python 3.11 venv (uv) on the SSD; installed numpy, pandas, pyarrow, tables, h5py, kaggle; GitHub CLI login.
- **Where:** Mac: MacBook Air, base Apple M2 (4P+4E cores), 8 GB RAM; SSD is ExFAT (no symlinks, `._*` files).
- **Learned:** memory (8 GB vs the 15 GB assumed in the plan) is the main local constraint.
  Decisions recorded in `docs/02_decisions_and_setup.md`; credits in `CREDITS.md`.

## 2026-12-04 · P0 · Research and plan (cloud session)
- Literature review and plan in `docs/01_research_and_plan.md`. No code run.
