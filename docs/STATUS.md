# Status

_Updated 2026-12-04_

**Done**
- Plan agreed (`01_research_and_plan.md`); decisions in `02_decisions_and_setup.md`.
- Mac set up (M2, 8 GB): repo on SSD, Python 3.11 venv, GitHub and Kaggle access.
- D1: all LargeST raw files downloaded (36.8 GB) and inspected, 2017–2021. Main findings: raw data is 5-min;
  missing data comes from whole sensors switching off (43 dark by 2021); COVID drop of −48% in Apr 2020;
  633 sensors are clean in every year.

**Running now**
- Nothing.

**Next**
1. D2: build the San Diego 15-min dataset (all years) with an explicit missing mask; time features; adjacency.
2. Seasonal-naive and LightGBM-quantile baselines on the Mac (E1 setup: train 2017 Jan–Oct, val Nov, calib Dec).
3. Prepare the Kaggle Graph WaveNet notebook.

**Kaggle GPU hours this week:** 0 h (of 30 h free quota)
