# Status

_Updated 2026-12-04 12:20 IST_

**Done**
- Plan (`01_research_and_plan.md`); decisions in `02_decisions_and_setup.md` (revised: **all experiments on Kaggle**).
- D1 raw-data inspection 2017–2021; D2 San Diego 15-min dataset + loader + E1/E2/E4 splits.
- Kaggle setup: private datasets `trafficuq-sd-data` and `trafficuq-code` (commit `b88d3af`);
  GWNet-quantile and STID-quantile models; one training script; parallel launcher (one process per GPU).
- K1: Kaggle CPU notebook, tests 10/10 and smoke run of both models pass.

**Running now**
- K2: GPU timing run on **T4 x2** (`trafficuq-gpu-timing`, pushed 12:16 IST): GWNet and STID, 2 epochs,
  single run vs two runs in parallel, AMP vs fp32.

**Next**
1. Full GPU schedule (runs paired per session, GPU hours per experiment, weekly total vs 30 h) → **for your approval before launch**.
2. CPU notebooks: metrics, seasonal-naive, LightGBM-quantile, conformal methods.

**GPU hours this week** (quota week ends Sat 2026-12-05 00:00 UTC = 05:30 IST)

| run | accelerator | parallel runs | GPU hours |
|---|---|---|---|
| K1 cpu_tests | CPU | – | 0 |
| K2 gpu_timing | T4 x2 | 1 and 2 | running |
| **total used / quota** | | | **0.00 h / 30 h** (before K2) |
