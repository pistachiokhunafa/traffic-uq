# Status

_Updated 2026-12-05 14:00 IST_

**Done**
- Plan (`01`), decisions and Kaggle limits (`02`); **all experiments run on Kaggle**.
- D1 raw-data inspection; D2 San Diego 15-min dataset, loader, E1/E2/E4 splits.
- Kaggle private datasets (data + code `b88d3af`); GWNet-/STID-quantile; parallel launcher.
- K1 (CPU): tests 10/10, smoke run of both models.
- K3 (CPU): per-GPU job queues tested and working (code `9eea0a1`).
- K2 (T4 x2): timing. Two parallel runs = 2× throughput; AMP 2.3× faster than fp32;
  GWNet 234 s/epoch, STID 53 s/epoch; quota = 1 h per session hour.

**Running now**
- **S4** (pushed 14:10 IST, kernel `trafficuq-gpu-s4`): GWNet E4 seed 0 ‖ seed 1 on T4 x2, max 50 epochs,
  patience 10, training capped at 630 min; estimate ≤ 10.9 h. Uses this week's expiring quota.
- **S1** (pushed 14:33 IST, `trafficuq-gpu-s1`): GWNet E1 seed 0 ‖ seed 1, ≤ 3.45 h. **Queued**; if it runs
  alongside S4, Kaggle allows 2 GPU sessions at once and S2, S3 follow tonight.
- **C1** (pushed 15:22 IST, `trafficuq-cpu-c1`, CPU, code `10d13b7`): seasonal-naive E1/E2/E4 + all conformal
  methods + scoring, ~1.5 h. Also shows whether a CPU session runs alongside GPU sessions.

**Next**
1. GPU schedule **approved** (`docs/03_gpu_schedule.md`: max 50 epochs, patience 10). After S4: S5, S1, S2, S3,
   S6, S7, then E3 sessions S8–S10 (one session at a time).
2. CPU side **tested on Kaggle (K4: 29/29 tests, full pipeline smoke OK)**; sessions C1–C4 ready to launch
   (no GPU quota) on your go:
   - `src/trafficuq/metrics.py`, `conformal.py` (split CQR, ACI global/node, graph-pooled ACI, DtACI,
     quantile tracking; all with delayed feedback), `runio.py`; tests in `tests/test_metrics_conformal.py`
     (incl. synthetic drift test).
   - `scripts/seasonal_naive.py`, `scripts/lgbm_quantile.py`, `scripts/score_conformal.py`.
   - Kaggle: `cpu_tests` (+ full pipeline smoke test), CPU sessions C1 (seasonal-naive E1/E2/E4),
     C2–C4 (LightGBM E1/E2/E4), each with all conformal methods and scoring.

**GPU hours** (quota week ends Sat 2026-12-05 00:00 UTC = 05:30 IST)

| run | accelerator | parallel runs | GPU hours |
|---|---|---|---|
| K1 cpu_tests | CPU | – | 0 |
| K2 gpu_timing | T4 x2 | 1 and 2 | 0.82 |
| S4 GWNet E4 s0, s1 | T4 x2 | 2 | running (≤ 10.9) |
| S1 GWNet E1 s0, s1 | T4 x2 | 2 | queued (≤ 3.45) |
| K3 cpu_tests v2 | CPU | – | 0 |
| K4 cpu_tests v3 | CPU | – | 0 |
| C1 seasonal-naive E1/E2/E4 (v1) | CPU | 2.55 h session | 0 – done; superseded by v2 (infinite-width flaw) |
| C1 v2 (re-run with fix, code 248d0cc), pushed 18:04 | CPU | ~2.5 h | 0 (pushed) |
| C2 LightGBM E1 (code 248d0cc), pushed 18:04 | CPU | ~5 h | 0 (pushed; tests 2 CPU sessions at once) |
| S1 GWNet E1 s0‖s1 | T4 x2 | 2 | **3.23 h – done** (scoring pending) |
| N1 score GWNet E1 s0 ‖ s1 (all conformal methods), pushed 20:1x | CPU | 2 processes | running (est. ~1.3 h) |
| C3 LightGBM E2, pushed 20:25 | CPU | – | running (est. 3.5 h) |
| C4 LightGBM E4, pushed 20:25 | CPU | – | running (est. 4 h) |
| S2 (+S7 merged): GWNet E1 s2 → STID E2 s0 ‖ GWNet E2 s0 → STID E2 s1, s2 | T4 x2 | 2 | waiting for a free GPU slot (est. 4.7 h) |
| S3 GWNet E2 s1 ‖ E2 s2, pushed 19:47 | T4 x2 | 2 | running (est. 3.38 h) |

Kaggle quota at 19:04 IST: **8.90 h used, 21.10 h left**, resets 05:30 IST Sat 5 Dec.
| S2 (+S7) GWNet E1 s2, E2 s0; STID E2 ×3 | T4 x2 | 2 | **~4.3 h – done** |
| S6 STID E1 ×3 | T4 x2 | 2 | **1.04 h – done** |
| S5 GWNet E4 s2; STID E4 ×3 | T4 x2 | 2 | running (est. 10.9 h) |
| S8 GWNet R18 s0 ‖ R20 s0 | T4 x2 | 2 | **~3.5 h – done** |
| S11 GWNet+seas E1 s0 ‖ s1, pushed 16:05 | T4 x2 | 2 | running (est. 3.5 h) |
| **total used / quota** | | | **1.21 h / 30 h** at 14:33 IST |

Kaggle quota at 19:47 IST: 9.67 h used, 20.33 h left.

E3 code written (R18/R20 splits, finetune_nn.py, S8–S10 in sessions.json); code dataset at 20ef6f3. cpu_tests v4 (E3 smoke) push refused (max 5 CPU sessions); push when a CPU session ends.
Analysis code written: `scripts/stitch_runs.py` (E3 yearly-retrain assembly), `scripts/aggregate_scores.py` (tables + figures); smoke-tested in cpu_tests v4.

### 2026-12-05 08:00 IST
- Done overnight: S3 (3.33 GPU h), S4 (9.88 GPU h), C1 v2, N1 (GWNet E1 scored). C2 killed at the 12 h CPU limit;
  C3/C4 will be too (~08:25). Replaced by L1–L6 (lighter LightGBM, split by horizon).
- Running: GPU S2(+S7), S6 (pushed 07:37); CPU cpu_tests v4 (07:37), N2, N3 (07:42), C3, C4 (to be killed).
- Next: L1–L6 when CPU slots free; S5 when a GPU slot frees; then S8–S10.
- Quota week 5–11 Dec: 30 h, reset Sat 12 Dec 05:30 IST.

### 2026-12-05 08:35 IST
- Done: N2, N3 (GWNet E2/E4 scored, 0.67 h / 0.63 h). C3/C4 killed at 12 h as expected.
- Running: GPU S2(+S7), S6; CPU cpu_tests v4, L1–L4 (pushed 08:29).
- Next: L5, L6 when CPU slots free; S5 when a GPU slot frees; scoring of S2/S6 outputs; S8–S10.

### 2026-12-05 09:30 IST
- Done: S6 (STID E1 ×3), cpu_tests v4 (2 bugs fixed: fine-tune epochs, stitch first year).
- Running: GPU S2(+S7), S5 (pushed 09:24, ~10.9 h); CPU L1–L4, N4 (score S6).
- Next: cpu_tests v5 and L5, L6 when CPU slots free; N5 after S2; S8 when S2's GPU slot frees; N6 after S5; S9, S10.

### 2026-12-05 12:30 IST
- Done: S2 (5 models, ~4.3 GPU h), N4 (STID E1 scored), L3, L4 (LightGBM E2 + scoring).
- Running: GPU S5 (started after 10:29), S8 (pushed 12:20); CPU L1, L2, N5 (score S2), cpu_tests v5, L5 (pushed 12:20).
- Next: L6 when a CPU slot frees; N6 after S5; S9, S10 after S8/S5 free the GPU slots; then stitching and E3 scoring.

### 2026-12-05 14:00 IST
- Done: L2 (LightGBM E1 h=4, 12), cpu_tests v5 (both E3 fixes confirmed; small aggregate fix made locally).
- Running: GPU S5, S8; CPU L1, N5, L5, L6 (pushed 13:55). One CPU slot free.
- Next: N6 after S5; S9, S10 when GPU slots free; stitching and E3 scoring after S8–S10.

### 2026-12-05 14:30 IST
- Decision: main results exclude COVID (Mar 2020 – Dec 2021); E2/E4 kept as a COVID appendix. Tables and
  figures rebuilt (`results/tables/` main, `results/tables_covid_appendix/`). Nothing on Kaggle changed.

### 2026-12-05 15:25 IST
- New: seasonal inputs for GWNet/STID coded and unit-tested; cpu_tests v6 (Kaggle smoke) running.
- Running: GPU S5, S8; CPU L1, N5, L5, L6, cpu_tests v6.
- Next: S11/S12 (seasonal-input models, ~7 GPU h) after approval; N6 after S5; S9, S10.

### 2026-12-05 15:00 IST
- Done: L1 (LightGBM E1 complete), N5 (S2 runs scored).
- Running: GPU S5, S8; CPU L5, L6, cpu_tests v6, F1 (feature cross-check).
- Next, when GPU slots free: S11, S12 (seasonal inputs; approved), then S9 (merged E3 E1 session). N6 after S5.

### 2026-12-05 15:30 IST
- Plan (user, 2026-12-05): finish the separate models first (S11/S12 seasonal-input GWNet/STID, S9 E3), then
  combine models (quantile averaging of GWNet(+seas) and LightGBM, weights per horizon tuned on validation,
  then the conformal methods). Combination: CPU only, no GPU quota.

### 2026-12-05 16:10 IST
- Done: S8 (GWNet R18/R20), L5, cpu_tests v6 (seasonal smoke OK), F1 v2 (holiday edge case found and fixed).
- Running: GPU S5, S11 (pushed 16:05); CPU L6, F1 v3.
- Next: S12 when S5 ends (with N6 to score S5); then S9; N7 after S11+S12; then model combination.

### 2026-12-05 19:10 IST
- Done: L6 (all LightGBM runs complete), F1 v3 (seasonal inputs verified on real data).
- Running: GPU S5, S11. CPU: none (all CPU work waits for S5/S11/S12 outputs).
- Next: S12 + N6 when S5 ends; S9 after; N7 after S11+S12; model combination.

### 2026-12-05 20:35 IST
- Done: S11 (GWNet + seasonal inputs: MAE h12 16.7 vs 26.0 without, 17.7 LightGBM), S5 (E4 models, appendix).
- Running: GPU S12, S9; CPU T1 (GWNet yearly retrain), N6 (score S5), N7a (score S11).
- Next: N7b after S12; scoring/stitching of S9 outputs; model combination; final tables and report.
- GPU hours this week: ~21.4 used; ~26 of 30 after S12 and S9.

### 2026-12-05 20:45 IST
- Done: T1 (GWNet yearly retrain: 2019 MAE h12 23.9 -> 21.6; best with quantile tracking).
- Waiting in Kaggle's GPU queue: S12, S9. Running CPU: N6, N7a.

### 2026-12-05 21:00 IST
- Running CPU: N6, N7a, P1, P2. Queued GPU: S12, S9.
- Ready to push when inputs exist: T2 (after S9), M1 (after P1+P2), M2 and N7b (after S12).

### 2026-12-06 01:10 IST
- Done: N7a (GWNet + seasonal: best model and best calibrated), N6.
- Running CPU: P1, P2. GPU S12, S9 queued since 20:30 (no start yet).
- Next: M1 after P1+P2; N7b, M2 after S12; T2 after S9; final tables and report.

### 2026-12-06 01:25 IST
- S12 re-pushed 01:17 and RUNNING (Kaggle gave a T4, both job queues on GPU 0; est. 4–4.5 h). S9 still QUEUED.
- Running CPU: P1, P2. Quota left (user, 01:10): 8.5 h.

### 2026-12-06 08:25 IST
- Done: S12 (STID+seas ×3 OK; GWNet+seas s2 test predictions lost to a full disk), S9 (all E3 runs OK), P1, P2.
- Running: CPU M1, T2. Queued GPU: S13 (re-predict GWNet+seas s2, ~0.3 h). Quota left ~1 h.
- Next: N7b and M2 after S13; final tables, figures, report.

### 2026-12-06 08:50 IST
- Final report draft: `docs/04_final_report.md` (pending: STID+seas scores, combination, monthly fine-tune).
  Figures: `scripts/report_figures.py` -> `results/figures/fig_models_by_horizon.png`, `fig_methods_h12.png`,
  `fig_repair_by_year.png` (re-run when the last results arrive).

### 2026-12-06 09:05 IST
- T2 failed (errored S9/S12 outputs cannot be attached). Running: M1 (CPU). Queued: S13 (will fail for the same
  reason). Waiting for running results before deciding on recovery (user).

### 2026-12-06 11:05 IST
- Done: M1 (combination GWNet+seas & LightGBM: best overall, Winkler h12 100.3 vs 103.6).
- Nothing running on CPU. S13 queued (will fail). Open: recovery of S9/S12 outputs (re-upload, re-run after
  Sat 12 Dec, or skip) — user to decide.

### 2026-12-06 14:35 IST
- Running: T2b (CPU), N7c (CPU), S13b (GPU, ~20 min; last GPU hour of the week). Next: N7d after S13b.

### 2026-12-06 17:30 IST
- Done: T2b, N7c, S13b (all scored and in the tables/reports). Running: N7d (CPU, GWNet+seas s2 scoring).
- GPU: S13b used 8 min of the last hour (about 50 min left); quota resets Sat 12 Dec.

### 2026-12-06 18:00 IST
- Done: N7d. **All planned main-scope experiments are scored**; nothing running on Kaggle.
- Optional next: combine STID+seas with LightGBM; monthly fine-tuning of seasonal-input models; MAPIE cross-check.

### 2026-12-06 launch of B1-B3
- Running: B1, B2, B3 (CPU; per-day scores for bootstrap CIs). Next: fetch, check pooled means vs tables, run
  bootstrap_ci.py -> results/tables/bootstrap_ci.csv.

### 2026-12-06 23:00 IST
- Done: B1-B3 and the bootstrap (`results/tables/bootstrap_ci.csv`). Nothing running on Kaggle.

### 2026-12-06 23:20 IST
- Running: M3, M4 (CPU combinations). GPU: ~50 min left this week (resets Sat 12 Dec).

### 2026-12-07 08:45 IST
- Done: M3, M4 (best forecaster = 3-model combination). Nothing running on Kaggle.

### 2026-12-07 08:40 IST
- Running: S14 (GPU, STID+seas monthly fine-tune, ~35-40 min; uses the last of this week's GPU quota).

### 2026-12-07
- Done: S14 (GPU 12 min; roughly 35 min of quota left this week). Running: N8 (CPU scoring).

### 2026-12-07
- Done: N8. Nothing running on Kaggle. GPU ~35 min left this week. Next (after Sat 12 Dec): GWNet+seas fine-tune.

### 2026-12-07 10:15 IST
- Done: week-block bootstrap, holiday and hour-of-day analyses. Queued: S15 (GPU). Next: N9 after S15.

### 2026-12-07 13:20 IST
- S15 sat QUEUED ~4 h; user deleted it; re-pushed 13:18 (P100 request -> T4), QUEUED again at 13:21. If it stays queued: drop seeds 1-2 for this week.
