# Status

_Updated 2026-12-04_

**Done**
- Plan agreed (`01_research_and_plan.md`); decisions in `02_decisions_and_setup.md`.
- Mac set up (M2, 8 GB): repo on SSD, Python 3.11 venv, GitHub and Kaggle access.
- D1: all LargeST raw files downloaded (36.8 GB) and inspected, 2017–2021. Main findings: raw data is 5-min;
  missing data comes from whole sensors switching off (43 dark by 2021); COVID drop of −48% in Apr 2020;
  633 sensors are clean in every year.
- D2: San Diego 15-min dataset built (175,296 steps × 716 sensors, missing kept as NaN), identical to
  LargeST's processing for 2019; loader and E1/E2/E4 splits in `src/trafficuq/data.py`; 10 tests pass.

**Running now**
- Nothing.

**Next**
1. Metrics (masked MAE/RMSE, pinball/CRPS, coverage, width, Winkler) with tests.
2. Seasonal-naive and LightGBM-quantile baselines on the Mac (E1 setup: train 2017 Jan–Oct, val Nov, calib Dec).
3. Prepare the Kaggle Graph WaveNet notebook.

**Kaggle GPU hours this week:** 0 h (of 30 h free quota)
