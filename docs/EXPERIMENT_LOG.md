# Experiment log

Newest entry at the top. Experiment IDs follow `01_research_and_plan.md` §5.3:
D = data steps, E1 forward decay, E2 COVID break, E3 repair strategies, E4 more history.

---

## 2026-12-04 · D1 · Download and inspect LargeST raw data, 2017–2021
- **Ran:** `scripts/download_largest.sh` (Kaggle `liuxu77/largest`), `scripts/inspect_raw.py` (per year),
  `scripts/analyse_raw_years.py` (cross-year). No model, no seed.
- **Where:** Mac (M2, 8 GB). **Time:** download 36.8 GB in 12 min (11:01–11:13); per-year inspection
  54 s for all five years; cross-year analysis 47 s. Only San Diego columns are read (~0.3 GB/year as float32).
- **Files:** `ca_his_raw_{2017..2021}.h5` (7.23 GB each; 2020 is 7.25 GB, leap year), `ca_meta.csv`
  (8,600 sensors), `ca_rn_adj.npy` (8600×8600 float64). Pandas fixed-format frame `t/block0_values`,
  float64, columns in `ca_meta.csv` order, a full **5-min** index (105,120 rows; 105,408 in 2020), no index gaps.
- **San Diego = District 11 = 716 sensors**, all mainline; IDs 6931–7646 contiguous in the adjacency.
- **Key numbers** (details in `results/data_inspection/`, figures `results/figures/d1_*.png`):

  | year | missing % | sensors with no data | sensors >10% missing | median flow (veh/5 min) | values = 999 |
  |---|---|---|---|---|---|
  | 2017 | 2.7 | 11 | 36 | 222 | 175 |
  | 2018 | 1.4 | 8 | 11 | 223 | 214 |
  | 2019 | 2.2 | 0 | 32 | 220 | 207 |
  | 2020 | 4.1 | 19 | 45 | 166 | 82 |
  | 2021 | 6.0 | 43 | 43 | 201 | 73 |

  - **Missing data comes in blocks of whole sensors switching off**, not random gaps: sensors going dark and
    staying dark to the end of 2021: 8 in Aug 2019, 9 in Sep 2019, 2 in Oct 2019, 7 in Apr 2020, 17 in Oct 2020
    (43 in total). Some sensors that were empty in 2017 come back later. 53 sensors are fully empty in at least one year.
  - **633 sensors have <5% missing in every year** (same set at <10%); 656 have <50%.
  - **The 12 all-missing timestamps per year are exactly the spring-forward DST hour** (02:00–02:55 on the
    second Sunday of March). The index is local time with that hour left empty.
  - **COVID break is large:** monthly mean flow on the stable 633-sensor panel falls from 258 (Apr 2019) to
    133 (Apr 2020), −48%; partial recovery by Oct 2020 (220), second dip Dec 2020–Jan 2021 (192),
    near 2019 levels by mid-2021 (247 in Jun 2021 vs 260 in Jun 2019).
  - 999 appears as the maximum in every year (73–214 values on 9–18 sensors): likely a detector cap. Rare (<3e-6).
  - Values are non-negative integers; 0.15–0.28% exact zeros.
  - Adjacency (San Diego block): 17,319 directed off-diagonal edges, median out-degree 20, asymmetric
    (7,422 one-way pairs), weights 0.01–1, self-loops = 1; 7 weakly connected components (one of 704 nodes);
    8 sensors without outgoing edges; 11 edges to other districts are dropped by the subset.
- **Learned / implications for D2 (building the 15-min dataset):**
  - LargeST's own pipeline (`data/ca/process_ca_his.ipynb`) uses `resample('15T').mean().round(0)` and then
    **`fillna(0)`**, so missing and true-zero flow become the same. We keep the LargeST unit (veh per 5 min,
    averaged over 15 min) but keep an explicit missing mask, and mask missing values in loss and metrics.
  - Sensor outages are themselves a year-to-year shift. Coverage must be reported both on all observed values
    and on the stable 633-sensor panel, so that sensor dropout is not confused with calibration drift.
  - LargeST's `generate_data_for_training.py` uses `DataFrame.append` (removed in pandas 2) and a 60/20/20
    split of one period, so we write our own multi-year loader as planned.
  - A full year (7.2 GB float64) does not fit in 8 GB RAM; reading the San Diego slice with h5py does.

## 2026-12-04 · D0 · Local setup
- **Ran:** cloned `start-the-up` (branch `claude/jolly-euler-5o566y`) to the T7 Shield SSD; created
  Python 3.11 venv (uv) on the SSD; installed numpy, pandas, pyarrow, tables, h5py, kaggle; GitHub CLI login.
- **Where:** Mac: MacBook Air, base Apple M2 (4P+4E cores), 8 GB RAM; SSD is ExFAT (no symlinks, `._*` files).
- **Learned:** memory (8 GB vs the 15 GB assumed in the plan) is the main local constraint.
  Decisions recorded in `docs/02_decisions_and_setup.md`; credits in `CREDITS.md`.

## 2026-12-04 · P0 · Research and plan (cloud session)
- Literature review and plan in `docs/01_research_and_plan.md`. No code run.
