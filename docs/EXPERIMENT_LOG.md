# Experiment log

Newest entry at the top. Experiment IDs follow `01_research_and_plan.md` §5.3:
D = data steps, E1 forward decay, E2 COVID break, E3 repair strategies, E4 more history.

---

## 2026-12-07 · Week-block bootstrap, holidays, time of day (Mac, from result files); S15 queued
- **Week blocks** (`bootstrap_ci.py --block week`, 113 Monday-Sunday weeks, 1,000 resamples, seed 0 ->
  `tables/bootstrap_ci_week.csv`): CI width x1.14 (median) vs day blocks; 69/77 significant (72 with days); the 3
  that drop are the borderline ones (graph ACI for STID and 3-model, STID+seas vs GWNet+seas after QT).
- **Holidays** (`scripts/holiday_hour_analysis.py` -> `tables/holiday_effect.csv`): 29 holiday / 49 echo / 712
  normal days. 3 h MAE normal / echo / holiday: 3-model 15.2 / 21.4 / 27.0; STID+seas 15.7 / 22.1 / 29.5; GWNet+seas
  15.8 / 24.5 / 26.6; plain STID 21.1 / 23.3 / 42.3; STID+seas fine-tuned 15.0 / 21.5 / 38.8. QT coverage on
  holidays 0.80-0.89. Seasonal inputs help on holidays (STID -30%) but hurt on echo days (GWNet+seas 24.5 vs
  GWNet 23.4); fine-tuning forgets holidays.
- **Time of day** (`tables/hourly_calibration.csv`, `figures/fig_hourly_coverage.png`; runs whose test stops at
  Feb 2020 only — the other runs' hourly.csv covers their whole test period): QT on the 3-model combination
  0.87-0.88 at 1-5 am, 0.90-0.91 by day (one correction per sensor, not per hour); split CQR up to 0.94 at night.
- **S15** (GPU, STID+seas fine-tune s1/s2) pushed 09:20 IST, still QUEUED at 10:12. N9 (scoring) defined.

## 2026-12-07 · N8: monthly fine-tune of STID + seasonal inputs gives a small gain
- **Ran:** N8 (CPU, 0.8 h, exit 0): full scoring + per-day scores of ft_stid_seas_E1_s0 (S14). Bootstrap now labels
  updated runs separately (`stid_seas@ft`) and pairs them with seed 0 of the never-updated model.
- **Fine-tuned vs never updated (seed 0):** MAE h=1/4/12 11.58 / 13.89 / 16.30 vs 11.74 / 14.12 / 16.61 (−1.4 /
  −1.6 / −1.9%, all significant); Winkler after QT 67.3 / 84.6 / 103.9 vs 68.5 / 85.6 / 102.5 (−1.8%, −1.2%
  significant; +1.4% at 3 h, n.s. [−1.46, +4.76]). By year, 3 h MAE 16.1 / 16.6 / 15.8 vs 16.2 / 17.0 / 16.6;
  QT score 102.1 / 106.1 / 102.1 vs 99.6 / 105.1 / 104.6. Raw under-covered sensors 1.6% / 2.9% vs 5.1% / 10.6%.
- **Lesson:** with seasonal inputs most drift is already absorbed; fine-tuning adds ~2% on MAE (vs 16-18% for
  plain models) and nothing for 3 h intervals after QT. Reports 04/05 updated (05: new 5.7b).

## 2026-12-07 · S14 done (STID+seas monthly fine-tune, 12 min GPU); N8 scoring launched
- **S14** (T4): COMPLETE, 12.2 min (25 fine-tunes ~26 s each + 68 s prediction), far below the 30-35 min estimate
  (the plain-STID timing scaled by the per-epoch ratio overestimated it). Fine-tune lr 2e-4 (base 2e-3 x 0.1).
  Fine-tune pinball falls within each month (e.g. 2018-02: 4.33 -> 4.03); monthly test pinball 3.86-4.87.
- **N8** (CPU) pushed: full scoring + per-day scores of ft_stid_seas_E1_s0.

## 2026-12-07 · S14 launched: monthly fine-tune of STID + seasonal inputs (seed 0)
- User asked to use the remaining ~50 min of GPU quota. Measured S9 fine-tune times: plain STID 12 min, plain
  GWNet 51 min; seasonal STID trains ~2.6x slower per epoch -> ~30-35 min; seasonal GWNet ~50+ min (does not fit;
  after the quota reset Sat 12 Dec).
- Downloaded stid_seas_E1_s0 best.pt from S12 and uploaded it as private dataset `trafficuq-reruns-models`.
- **S14** (GPU, P100 request -> T4, 08:38 IST): `finetune_nn.py --base-run stid_seas_E1_s0 --epochs-per-month 5
  --lr-factor 0.1 --max-months 27` (same settings as the plain fine-tunes). Next: CPU scoring + per-day scores.

## 2026-12-07 · M3, M4: 3-model combination is the best forecaster
- **Ran:** M3 (CPU, 0.8 h) and M4 (CPU, 0.9 h), all steps exit 0. Weights on validation: STID+seas & LGBM 0.7–0.8
  STID; GWNet+seas vs STID+seas ~0.5 (0.3–0.4 GWNet at h=12), then 0.8–0.9 networks vs LightGBM.
- **3 h results (3 seeds):** MAE / CRPS / raw cov / Winkler raw / Winkler QT
  - 3-model (GWNet+seas, STID+seas, LGBM): **15.97 / 9.61 / 0.909 / 99.1 / 98.1**
  - STID+seas & LGBM: 16.27 / 9.81 / 0.904 / 101.2 / 99.9
  - (GWNet+seas & LGBM, 2 seeds: 16.30 / 9.82 / 0.905 / 101.2 / 100.3)
- **Bootstrap** (added to `tables/bootstrap_ci.csv`): 3-model − GWNet+seas & LGBM: MAE −0.32 [−0.39, −0.26], QT
  −2.26 [−2.89, −1.71]; 3-model − STID+seas & LGBM: QT −1.85 [−2.07, −1.65]; STID+seas & LGBM vs GWNet+seas & LGBM:
  all n.s. (tied). QT vs raw significant for both new combinations at all horizons. Graph ACI: −1.1% (sig.) for
  STID+seas & LGBM, +0.4% (borderline sig., worse) for the 3-model combination.
- Figures now show the 3-model combination instead of GWNet+seas & LGBM. Reports 04/05 updated (05: new 5.1b).

## 2026-12-06 · M3, M4 launched: STID+seas & LightGBM, and the 3-model combination
- **M3** (CPU): quantile averaging STID+seas s0-2 with LightGBM (P1/P2 predictions), one weight per horizon on
  validation; full scoring (score_conformal) + per-day scores (score_daily) for the bootstrap.
- **M4** (CPU): GWNet+seas s0/s1/s2p averaged with STID+seas (same seed), then with LightGBM; weights tuned on
  validation at each step; same scoring. Test limited to Jan 2018 – Feb 2020 (STID+seas predictions were
  trimmed). No GPU used.

## 2026-12-06 · B1-B3 + bootstrap: day-block 95% CIs for the main comparisons
- **Ran:** B1 (13 min), B2 (9 min), B3 (18 min), Kaggle CPU, all exit 0; 17 runs of `score_daily.py`. Check:
  pooled means match `tables/overall.csv` for all 240 (model, seed, method, h) cells within 0.002 (rounding);
  790 days each. LightGBM P1/P2 predictions reproduce L1/L2 exactly. Bootstrap on the Mac (0.6 s):
  `results/tables/bootstrap_ci.csv`, 1,000 resamples, seed 0, paired, seed-averaged days.
- **Results** (diff = A − B at 3 h unless noted, 95% CI):
  - QT vs raw: significant for all 7 models at 15 min, 1 h and 3 h (21/21); e.g. GWNet+seas 3 h −1.26
    [−1.53, −1.02], combination −0.88 [−1.04, −0.73], GWNet −11.1 [−11.6, −10.5].
  - Graph-pooled vs per-sensor ACI: significant small gains for 6 models (−0.3 to −1.1%; STID borderline
    [−0.93, −0.03]); GWNet+seas significantly worse, +3.56 [+2.83, +4.34].
  - STID+seas − GWNet+seas: MAE −0.15 [−0.27, −0.04], QT −0.91 [−1.70, −0.13], raw −0.78 [−1.67, +0.12] (n.s.).
    Within seed spread (std 0.27 / 0.09): treated as tied.
  - Combination − GWNet+seas: MAE −0.45 [−0.54, −0.36], QT −3.06 [−3.67, −2.41]. GWNet+seas − LightGBM: MAE
    −1.18 [−1.46, −0.92], QT −10.1 [−13.0, −7.7].
  - Split CQR − QT: +6.4 to +7.8% for all learned models (seasonal-naive +10.6%), all significant.
- **Caveats:** test-period variability only (no training randomness); single-day blocks ignore serial
  correlation, so CIs are likely somewhat narrow. Reports 04/05 updated (05: section 5.8).

## 2026-12-06 · B1-B3 launched: per-day scores for day-block bootstrap CIs
- New `scripts/score_daily.py` (per-day sums of AE / interval score / coverage / width; 90% level; raw, split
  per sensor, ACI per sensor, graph-pooled ACI, quantile tracking; h=1,4,12; test targets < 2020-03-01; same
  tuning code as score_conformal.py, so pooled means must match the main tables) and `scripts/bootstrap_ci.py`
  (790 test days resampled with replacement, 1,000 resamples, seed 0; paired differences on the same days;
  seed-averaged daily values; 95% percentile intervals). Synthetic test: known 2% effects found, nulls mostly
  non-significant.
- Pushed (CPU, code `6ad635e`): **B1** GWNet s0-2 + STID s0-2; **B2** GWNet+seas s0,s1,s2p + STID+seas s0-2;
  **B3** LightGBM (P1/P2 predictions), seasonal-naive and both GWNet+seas & LightGBM combinations (rebuilt;
  their predictions were never saved). Estimate 1.5-2 CPU-session hours, ~45-60 min wall.

## 2026-12-06 · N7d · GWNet + seasonal inputs seed 2 scored: 3 seeds now, consistent
- **Ran:** `trafficuq-cpu-n7d`, Kaggle CPU, 0.7 h, exit 0; scores gwnet_seas_E1_s2p (re-predicted in S13b from S12's
  best.pt).
- Seed 2 MAE h=1/4/12: 11.84 / 14.22 / 16.65 (seeds 0, 1: 16.84, 16.75). 3-seed means: MAE 11.86 / 13.05 / 14.29 /
  16.75; Winkler h=12 raw 104.7 (cov 0.886), QT 103.4, split per sensor 110.0, ACI per sensor 118.8, graph-pooled
  ACI 122.3, DtACI 116.5. Rankings unchanged; STID+seas (16.60 / 102.5) stays slightly ahead.
- All planned main-scope experiments are now scored. Reports 04/05, tables, figures updated.

## 2026-12-06 · N7c, T2b, S13b: STID+seas best single model; monthly fine-tuning beats yearly retraining
- **Ran:** T2b (CPU, 2.2 h), N7c (CPU, 1.3 h), S13b (GPU T4, 8 min, predict-only), all exit 0. Code `cae04f4`.
  Inputs from the re-uploaded datasets. Main scope (test Jan 2018 – Feb 2020), h=12 unless noted.
- **STID + seasonal inputs (3 seeds):** MAE h=1/2/4/12 11.80 / 12.91 / 14.17 / 16.60 (GWNet+seas 11.88 / 13.10 /
  14.32 / 16.80); seed std 0.27. Winkler: raw 103.9 (cov 0.889), QT **102.5**, split per sensor 109.2, ACI per
  sensor 117.2, graph-pooled ACI 115.9 (-1.1% vs ACI), DtACI 114.6. Sensors > 5 pp under target, raw: 5.4% / 10.8%
  (2018 / 2019). Best single model, ~60% of GWNet+seas training time, no graph convolution.
- **Repair strategies** (seed 0), MAE / Winkler QT over the test period:
  - GWNet: never 22.8 / 131.6; yearly retrain 21.4 / 124.0; **monthly fine-tune 18.7 / 112.4**.
  - STID: never 22.0 / 131.1; yearly retrain 21.1 / 125.4; **monthly fine-tune 18.5 / 114.4**.
  - Fine-tuned GWNet by year: MAE 18.6 / 18.9 / 18.6, raw cov90 0.89 / 0.89 / 0.90 (never updated 0.87 / 0.84 /
    0.84). Seasonal-input models, never updated, are still better (16.2–17.0).
- **Lesson:** fresh months beat a fresh year; better inputs beat both. Reports 04/05, figures and
  results_summary updated. N7d (score GWNet+seas s2 from S13b) pushed 17:08 IST.

## 2026-12-06 · Re-upload of the S9/S12 outputs as private datasets; T2b, N7c, S13b running
- Downloaded the needed S9 runs (stid_R18_s0, ft_gwnet_E1_s0, ft_stid_E1_s0; 7.6 GB) and S12 runs
  (stid_seas_E1_s0-s2 predictions, gwnet_seas_E1_s2 best.pt) to the SSD. Two network outages on the Mac side
  interrupted the download and the first uploads; scripts now wait for the connection and retry.
- `scripts/trim_run_test.py` cut the STID+seas test predictions to origins before 2020-03-01 (140,245 -> 75,841
  origins; S12 upload 16.5 -> 9.2 GB). The S9 fine-tunes were already limited to that period.
- Uploaded flat (`<run>__<file>`) as private datasets `trafficuq-reruns-s9` and `trafficuq-reruns-s12`; the
  notebooks rebuild run folders from them (`_unflatten_reruns`), and `kaggle_tool.py` takes a session's
  `datasets` list.
- Pushed (14:30 IST): **T2b** (CPU, STID yearly retrain stitched + scoring of it and both monthly fine-tunes),
  **N7c** (CPU, scoring STID+seas s0-s2), **S13b** (GPU, P100 request -> T4; re-predict GWNet+seas s2). All
  RUNNING past the run lookup that killed T2. Next: N7d (score GWNet+seas s2) after S13b completes.

## 2026-12-06 · M1 · Combining GWNet + seasonal inputs with LightGBM: best overall, small gain
- **Ran:** `trafficuq-cpu-m1`, Kaggle CPU, code `cae04f4`, 1.56 h, all steps exit 0. Quantile averaging of
  gwnet_seas_E1_s0/s1 with LightGBM E1 (P1/P2 predictions), weight per horizon tuned on the validation month by
  pinball loss: GWNet weight 0.7/0.8/0.7/0.6 (s0) and 0.6/0.7/0.7/0.6 (s1) for h=1/2/4/12. Validation pinball at
  h=12: 5.64 combined vs 5.95 GWNet+seas alone vs 6.31 LightGBM alone (s0).
- **Main results** (no COVID, 2 seeds), combination vs GWNet + seasonal alone:
  - MAE h=1 / 4 / 12: **11.7 / 14.1 / 16.3** vs 11.9 / 14.3 / 16.8. CRPS h=12 9.82 vs 10.15.
  - Winkler 90% after quantile tracking: **67.8 / 84.8 / 100.3** vs 68.7 / 86.4 / 103.6 (−1 to −3%).
  - Raw 90% coverage at 3 h 0.905 (0.883 alone): averaging widens the intervals slightly.
  - Graph-pooled ACI beats per-sensor ACI again for the combination (114.1 vs 115.4 at 3 h).
- **Lesson:** combining helps, but little, because both models now carry the same seasonal information.
- Report (`docs/04_final_report.md`) and figures updated. S13 still QUEUED (will fail: its input S12 errored).

## 2026-12-06 · T2 failed: outputs of errored sessions cannot be attached; X1 diagnostic
- **T2** (CPU) failed at once: "run stid_R18_s0 not found under /kaggle/input". **X1** (CPU, 2 min) listed the
  attached inputs: only S6's outputs were there; **S9 and S12 (status ERROR) are not attached**, although their
  files can be downloaded. Kaggle does not pass on outputs of errored sessions.
- Consequences: T2 (STID yearly retrain, monthly fine-tunes), N7b (STID+seas scoring) and S13 (needs S12's
  best.pt) cannot run as defined. M1 is unaffected.
- Options given to the user: re-upload the needed files as a private dataset (~18 GB), re-run S9/S12 after the
  quota reset (Sat 12 Dec), or skip. **User decision: wait for the running results first.**
- Lesson: a session must end with status COMPLETE for its outputs to be reusable; report/notebook errors after
  the runs (S9) or a full output disk (S12) make all its outputs unusable as inputs.

## 2026-12-06 · S12, S9 · STID + seasonal as strong as GWNet + seasonal; E3 runs done; S12 output disk full; S13, T2, M1 pushed
- **S12** (pushed 01:17, Kaggle T4, both queues on GPU 0; ran ~6 h): status ERROR. Cause: the 20.9 GB output disk
  filled up. 3 STID runs + 1 GWNet run with 4-year E1 test predictions (~5.6 GB each) do not fit. The STID runs had
  finished and are complete; GWNet+seas s2 trained all 50 epochs and saved best.pt and val/calib predictions, then
  failed writing test predictions; the notebook file itself was then truncated.
  - stid_seas_E1_s0: 50 ep (best 42), 121 min; MAE h1/h4/h12 11.17/13.51/16.36; cov90 0.905/0.897/0.886
  - stid_seas_E1_s1: 50 ep (best 50), 121 min; MAE 11.33/13.73/16.55; cov90 0.900/0.893/0.879
  - stid_seas_E1_s2: 41 ep (best 31, early stopping), 100 min; MAE 11.19/13.54/16.75; cov90 0.914/0.909/0.880
  - gwnet_seas_E1_s2: 50 ep, val MAE h1/h4/h12 12.28/15.44/19.30 (test predictions lost).
  - STID + seasonal inputs matches GWNet + seasonal (full-period MAE h=12 ~16.6 vs 16.7) at a third of the cost:
    with the seasonal inputs, the graph adds little at long horizons.
- **Fix:** `train_nn.py --predict-only RUN` reloads best.pt and only predicts. **S13** (pushed 08:20, ~0.3 GPU h)
  re-predicts GWNet+seas s2 as `gwnet_seas_E1_s2p`. Rule for later sessions: at most 3 E1 runs with test
  predictions per session.
- **S9** (the T4 x2 version that had been queued, ran 0.85 h): all 3 runs exit 0; status ERROR only because the
  session report expected training keys in the fine-tune summaries (fixed in gpu_session.py).
  - stid_R18_s0: 23 ep (best 13), 22 min; test 2019 MAE h1/h4/h12 12.83/16.66/21.50.
  - ft_gwnet_E1_s0: 27 months, 25 fine-tunes, 47 min fine-tuning; ft_stid_E1_s0: 25 fine-tunes, 11 min.
- **Pushed:** S13 (GPU, queued), T2 (CPU: STID yearly retrain stitched + scoring of both fine-tunes), M1 (CPU:
  GWNet+seas s0/s1 + LightGBM combination). GPU quota left (user, 08:20): ~1 h.

## 2026-12-06 · S12 re-pushed (01:17 IST) after a stuck GPU queue
- S12 (T4 x2, pushed 20:30) stayed QUEUED for 4.7 h with 8.5 GPU h quota left; S9 likewise. Queued sessions hold
  the 2 GPU-session slots, so a re-push is refused until one is cancelled. User cancelled S12 in the web UI.
- Re-pushed requesting a P100 with both queues on one GPU ("0a" GWNet+seas s2, "0b" STID+seas ×3; launcher now
  supports shared-GPU queues, `--max-train-minutes 480` on GWNet). Kaggle answered "Sessions run on the default GPU
  (NvidiaTeslaT4) instead" and **started it at once**. Both queues share GPU 0, so GWNet s2 runs slower while STID
  runs (estimate ~4–4.5 h instead of 3.5 h). Left running rather than risk another queue.
- Lesson: when T4 x2 sessions queue for hours, cancelling and re-pushing can start them immediately.

## 2026-12-06 · N7a, N6 · GWNet + seasonal inputs is the best model and best calibrated
- **N7a ran** (Kaggle CPU, code `0285c21`, 0.75 h, exit 0): all conformal methods on gwnet_seas_E1_s0, s1.
  **N6 ran** (1.25 h, exit 0): gwnet_E4_s2, stid_E4_s0–s2 (COVID appendix).
- **Main results** (no COVID, 2 seeds; GWNet + seasonal vs the previous best, LightGBM):
  - MAE h=1 / 4 / 12: **11.9 / 14.3 / 16.8** vs 12.6 / 15.8 / 17.9; original GWNet 12.7 / 16.7 / 21.9.
  - Winkler (90%) after quantile tracking h=1 / 4 / 12: **68.7 / 86.4 / 103.6** vs 74.2 / 96.0 / 113.5 (−7 to −10%);
    original GWNet 73.2 / 98.1 / 127.9 (−19% at 3 h).
  - Raw 90% coverage at 3 h 0.883 (GWNet 0.859). Sensors > 5 pp under target at 3 h, raw: 8.7% / 14.0% in
    2018 / 2019 (GWNet 20.6% / 32.9%).
- **Lessons:**
  - Giving the graph model yesterday and last week makes it best at every horizon; the remaining calibration gain
    is smaller because the raw model is already better calibrated (quantile tracking −1% at 3 h vs −8% for GWNet).
  - Ranking of methods is unchanged: quantile tracking ≥ raw > split CQR > DtACI > ACI. Graph-pooled ACI is now
    slightly worse than per-sensor ACI at 3 h (122.4 vs 119.0); it helped only for the weaker models.
- S12 and S9 still QUEUED on Kaggle's GPU queue at 01:07 IST (pushed 20:30).

## 2026-12-05 · P1, P2 pushed; T2, M1, M2 defined
- LightGBM predictions were not kept by L1–L6 (only models and scores), but the combination needs them.
  `lgbm_quantile.py --load-models RUN` re-predicts from the saved models without training (same features,
  models saved up to their best iteration). **P1/P2 pushed 20:55 IST** (Kaggle CPU, code `5689dd8`): LightGBM E1
  h=1,2 and h=4,12 from the L1/L2 models, predictions kept in the output for later sessions.
- `kaggle_tool.py`: CPU kernels can now be session inputs (e.g. "cpu-p1").
- Defined, waiting for inputs: **T2** (after S9: STID yearly retrain stitched and scored; both monthly fine-tunes
  scored), **M1** (after P1+P2: GWNet+seas s0, s1 combined with LightGBM, scored), **M2** (after S12+P1+P2: s2),
  **N7b** (after S12).

## 2026-12-05 · T1 · E3 yearly retrain, GWNet seed 0: retraining removes the 2019 drift
- **Ran:** `trafficuq-cpu-t1`, Kaggle CPU, code `0285c21`, 1.33 h, all steps exit 0. Stitched 140,245 test origins by
  issue year (2018: 35,053 from the 2017 model incl. origins issued 31 Dec 2017; 2019: 35,028 from R18;
  2020: 35,136 from E2; 2021: 35,028 from R20), then scored all conformal methods.
- **Main results** (no COVID; GWNet seed 0; 2018 is identical by construction; "2020" = Jan–Feb 2020):

  | h=12 (3 h) | 2019 never retrained | 2019 retrained | Jan–Feb 2020 never | Jan–Feb 2020 retrained |
  |---|---|---|---|---|
  | MAE | 23.9 | **21.6** | 24.3 | **19.4** |
  | raw 90% coverage | 0.843 | 0.878 | 0.841 | 0.901 |
  | Winkler, raw | 151.9 | 132.9 | 154.2 | 119.2 |
  | Winkler, split CQR | 150.2 | 139.9 | 156.0 | 135.2 |
  | Winkler, quantile tracking | 137.8 | **124.9** | 139.2 | **116.7** |

- **Lessons:** without retraining, GWNet's 3 h error grows from 21.4 (2018) to 23.9 (2019); a yearly retrain brings
  it back to 21.6. Retraining alone (raw 132.9) roughly matches quantile tracking without retraining (137.8);
  both together are best (124.9). Calibration and retraining fix different things (interval scale vs the
  forecast itself), so they add up.
- S12 and S9 (pushed 20:30) are QUEUED by Kaggle (no free T4 x2 yet), not refused.

## 2026-12-05 · S11, S5 · GWNet + seasonal inputs beats every model so far; E4 models done; S12, S9, N6, N7a pushed
- **S11 ran:** `trafficuq-gpu-s11`, code `0285c21` (seasonal inputs, extended holidays), Kaggle T4 x2, 2 parallel,
  wall 3.31 h = **~3.3 GPU h**, exit 0.
  - gwnet_seas_E1_s0: 50 ep (best 48, max_epochs), 218.1 s/ep; MAE h1/h4/h12 11.16/13.80/16.75; cov90 0.906/0.893/0.874
  - gwnet_seas_E1_s1: 50 ep (best 48, max_epochs), 228.4 s/ep; MAE h1/h4/h12 11.35/13.56/16.60; cov90 0.901/0.891/0.885
  - Both stopped at the 50-epoch cap with the best epoch at 48: still improving, so more epochs would likely help.
- **Preliminary comparison** (uncalibrated quick metrics, full E1 test 2018–2021, MAE h=1 / 4 / 12):
  GWNet + seasonal 11.2 / 13.7 / 16.7 (mean of 2 seeds) vs LightGBM 12.1 / 15.3 / 17.7, GWNet 12.6 / 17.7 / 26.0,
  STID 12.8 / 18.2 / 26.8. **The seasonal inputs cut GWNet's 3 h error by 36% and put it ahead of LightGBM at
  every horizon**, while keeping the graph's 15-min advantage. Raw 90% coverage at 3 h 0.87–0.89 (was 0.80–0.83).
  Main (no-COVID) numbers with calibration come from N7a.
- **S5 ran** (COVID appendix): `trafficuq-gpu-s5`, code `90b8bdb`, wall 9.23 h = **~9.2 GPU h** (estimate 10.9).
  - gwnet_E4_s2: 40 ep (best 30, early_stopping), 823.9 s/ep; MAE h1/h4/h12 11.98/17.68/28.34; cov90 0.892/0.844/0.774
  - stid_E4_s0: 17 ep (best 7, early_stopping), 173.4 s/ep; MAE h1/h4/h12 12.29/19.24/31.83; cov90 0.900/0.843/0.767
  - stid_E4_s1: 23 ep (best 13, early_stopping), 173.6 s/ep; MAE h1/h4/h12 12.36/19.10/29.97; cov90 0.908/0.845/0.793
  - stid_E4_s2: 30 ep (best 20, early_stopping), 173.3 s/ep; MAE h1/h4/h12 12.21/19.11/31.73; cov90 0.899/0.848/0.763
- **Pushed 20:30 IST:** GPU S12 (GWNet+seas s2 ‖ STID+seas ×3) and S9 (E3: STID R18 + monthly fine-tunes, no-COVID
  scope); CPU N6 (score S5), N7a (score S11). N7 split into N7a (S11) and N7b (S12).
- GPU hours this week (from Sat 05:30 IST): S2 4.3 + S6 1.0 + S8 3.5 + S5 9.2 + S11 3.3 = **~21.4 h**; S12 (~3.5)
  and S9 (~1.2) bring it to ~26 of 30.

## 2026-12-05 · T1 pushed; combination script ready
- **T1 pushed** 19:20 IST (Kaggle CPU, code `0285c21`): E3 yearly retrain for GWNet seed 0. Stitches by issue year
  2018 ← gwnet_E1_s0 (train 2017), 2019 ← gwnet_R18_s0, 2020 ← gwnet_E2_s0, 2021 ← gwnet_R20_s0, then scores all
  conformal methods. Main results use it up to Feb 2020 (2019 = the retrained model); 2020–21 go to the appendix.
- **`scripts/combine_runs.py`** (for the later model-combination step): quantile averaging of two forecasters,
  one weight per horizon chosen on the validation month by pinball loss (grid 0, 0.1, …, 1); calibration month and
  test untouched by tuning; output in the common run format for score_conformal.py. Handles LightGBM runs split
  by horizon. Synthetic test (A sharp at short horizons, B at long ones): weights 1.0 / 0.9 / 0.7 / 0.1 for h=1/2/4/12,
  blend beats both at h=2 and 4; quantiles stay monotone. Not run on real data yet (after the separate runs).

## 2026-12-05 · L6, F1 v3 · LightGBM E4 complete (COVID appendix); seasonal inputs verified on real data
- **F1 v3** (code `0285c21`): all 19 seasonal-input channels match the independent timestamp recomputation
  exactly on 366 origins (incl. 1 Jan 2017). 3.5% of forecast steps fall on one of the 13 holidays a year.
- **L6 ran** (Kaggle CPU, LightGBM E4 h=4, 12 + scoring, 3.1 h, exit 0). LightGBM is now complete for E1, E2, E4.
- COVID appendix, E4 (train 2017–19, test 2020–21): MAE h=1 / 4 / 12 LightGBM 11.4 / 14.5 / 17.0 vs GWNet
  11.8 / 18.3 / 30.4; Winkler h=12 after quantile tracking 100.6 vs 168.2.

## 2026-12-05 · S8, L5, K7, F1 v2 · GWNet yearly retrains; LightGBM E4 h=1,2; seasonal inputs pass smoke; holiday edge fixed; S11 pushed
- **S8 ran:** `trafficuq-gpu-s8`, Kaggle T4 x2, 2 parallel, wall 3.54 h = **~3.5 GPU h**, both exit 0.
  - gwnet_R18_s0 (train 2018-01..10, test 2019): 46 ep (best 36, early stopping), 180 min; MAE h1/h4/h12
    12.82/16.63/21.63; cov90 0.890/0.879/0.878.
  - gwnet_R20_s0 (train 2020-01..10, test 2021; COVID appendix only): 50 ep (best 50, max epochs), 212 min; MAE
    12.00/16.50/23.02; cov90 0.912/0.874/0.829.
- **L5 ran** (Kaggle CPU, LightGBM E4 h=1, 2 + scoring, 3.0 h, exit 0). COVID appendix tables rebuilt (20 runs).
- **K7 = cpu_tests v6** (code `0c094be`): 35/35 unit tests; **seasonal-input train + predict smoke passed for
  GWNet and STID** (shapes right, quantiles monotone, no NaN); fine-tune smoke passed. Failed again at the
  aggregate smoke on a header-less empty `dispersion.csv`; fixed (catch EmptyDataError).
- **F1 v2** (code `3ad84ac`, extended holidays): all channels matched except `hol_yday` at the very start of the
  data: for 1 Jan 2017 "yesterday" is 31 Dec 2016 (New Year's Eve), flagged by the check, set to 0 by the model
  input because it is before the data start. Fixed: holiday flags now follow the calendar before the data start
  too. The check script itself listed federal holidays only from 2017 (missed 26 Dec 2016); fixed. Dry run on
  synthetic data: all channels match. F1 v3 pushed (code `0285c21`).
- **S11 pushed** 16:05 IST (GWNet + seasonal inputs, E1 seeds 0, 1; code `0285c21`) into S8's GPU slot.

## 2026-12-05 · Analysis · What LightGBM E1 uses: last week, not the graph
- Share of total split gain per feature group, median (q=0.5) models of L1/L2 (read from the saved model files on
  the Mac, no training). Table: `results/lgbm_E1_feature_gain.csv`.

  | features | h=1 | h=2 | h=4 | h=12 |
  |---|---|---|---|---|
  | recent flow (last 3 h) | 78.9% | 45.6% | 7.1% | 1.8% |
  | yesterday / last week / 2 weeks at the target time | 13.7% | 45.6% | 83.4% | 89.3% |
  | neighbour flow (graph) | 0.1% | 0.1% | 0.1% | 0.2% |
  | calendar | 2.9% | 3.7% | 3.9% | 3.4% |
  | sensor info | 4.4% | 4.9% | 5.6% | 5.3% |

  Last week alone: 9% at h=1, 46–48% at h=4–12.
- **Lesson:** LightGBM's lead at 1–3 h comes from the seasonal lags. The graph features add nothing once a
  sensor's own history is known. This supports S11/S12 (seasonal inputs for GWNet/STID) and says the graph in
  GWNet may matter little at long horizons.

## 2026-12-05 · Holidays · Seasonal-input holiday flags extended
- **Change (user request):** the three holiday channels of the seasonal inputs now also flag the day after
  Thanksgiving, Christmas Eve and New Year's Eve (13 days a year: 10 US federal + 3). Computed from timestamps
  in `trafficuq.data.holiday_days`, so the Kaggle data set is unchanged. Only the seasonal-input models use it;
  LightGBM (already run) and the original models keep the federal list in `calendar.csv`.
- Tests: `test_holiday_days_extra` (e.g. 23 Nov 2018, 29 Nov 2019, 27 Nov 2020 flagged); seasonal-input test uses
  the new flags. F1 re-run on Kaggle (v2, code `3ad84ac`) with an independent re-implementation of the 3 extra days.

## 2026-12-05 · F1 · Seasonal-input cross-check on real data: all 19 channels match exactly
- **Ran:** `trafficuq-cpu-f1`, Kaggle CPU, code `6ff64d7`, a few minutes. 366 forecast origins (300 random +
  edge cases: first week of 2017, holidays, DST days, year ends) × 716 sensors × 12 steps.
- **Result:** maximum difference 0.0 on every channel between the model inputs and an independent
  timestamp-based recomputation. Time index is a regular 15-min grid (2017-01-01 00:00 to 2021-12-31 23:45, no
  gaps, no time zone), so 96 / 672 steps back is exactly 1 day / 1 week.
- Missing inputs: 1.8% (recent, yesterday and last week alike). 2.8% of forecast steps fall on a holiday.
  Holidays = US federal (10 per year, incl. Columbus and Veterans Day; day after Thanksgiving and Christmas Eve
  are not flagged).
- **How informative each input is** (used directly as the forecast; MAE, E1 test, no COVID; h=1 / 4 / 12):
  last reading 18.3 / 43.3 / 106.7; yesterday 39.3 / 39.6 / 39.0; **last week 24.0 / 23.8 / 23.5**; mean of
  last week's 5 readings 23.4 / 23.3 / 22.8. Last week is about as good as the trained neural models at 3 h
  (21.9), so it should help them most at long horizons. Yesterday is weaker (weekday vs weekend mix-ups), but the
  model can learn when to trust it from the day-of-week input.

## 2026-12-05 · L1, N5, F1 · LightGBM E1 complete; S2 runs scored; feature cross-check; E3 scope cut
- **L1 ran** (Kaggle CPU, LightGBM E1 h=1, 2 + scoring, 5.3 h, all steps exit 0). **N5 ran** (Kaggle CPU, code
  `5db8924`, all conformal methods on gwnet_E1_s2, gwnet_E2_s0, stid_E2_s0–s2, exit 0).
- **Main table (no COVID) now complete for E1:** GWNet 3 seeds, STID 3, LightGBM all horizons. MAE h=1 / 4 / 12:
  GWNet 12.7 / 16.7 / 21.9, STID 12.8 / 16.6 / 22.0, LightGBM 12.6 / 15.8 / 17.9: equal at 15 min, LightGBM ahead
  at long horizons. Quantile tracking best for every model (Winkler h=12: 127.9 / 129.8 / 113.5).
- **F1 pushed** (Kaggle CPU, code `6ff64d7`): `scripts/check_seasonal_inputs.py` recomputes every seasonal input
  channel independently from timestamps (pandas, 1 day / 7 days back) for 300 random origins plus edge cases
  (first week of 2017, holidays, DST days, year ends) and compares with Batcher; also checks the time grid is a
  regular 15-min grid, lists the holidays, and reports each input's MAE used directly as a forecast.
  Dry run on synthetic data: all channels match.
- **E3 scope cut** (user approved option 1, 2026-12-05): S9 and S10 merged into one session S9: STID R18 retrain,
  monthly fine-tune of STID and GWNet E1 for issue months Dec 2017 – Feb 2020 only (`--max-months 27`,
  25 fine-tunes, verified). E2 fine-tunes and STID R20 dropped (COVID appendix only). Saves ~1.5 GPU h and frees
  room for S11/S12 (seasonal inputs) this week.

## 2026-12-05 · Design · Seasonal inputs for the neural models (GWNet+seas, STID+seas)
- **Why:** LightGBM beats GWNet/STID at 3 h (MAE 17.9 vs 22.2, no-COVID E1) and is the only model that sees
  yesterday and last week. User's design: for every forecast step, the readings yesterday and one week
  earlier at ±30 min (5 each), the previous 3 hours, and holidays.
- **Inputs** (`train_nn.py --inputs seasonal`, 19 channels on the 12-step axis; slot k aligned with forecast
  step t+k): previous 3 h of flow, time of day, day of week; yesterday t+k−96+j and last week t+k−672+j for
  j = −2…+2; missing flags (recent, yesterday, last week); holiday flags of the forecast day, of yesterday's day
  and of last week's day. Latest value used: t−82, so no look-ahead (unit test changes all flows after the origin
  and checks the inputs are identical). GWNet: input width 3 → 19, rest unchanged. STID: one extra embedding of
  the 16 extra channels (hidden 4×32 → 5×32). Default `--inputs recent` gives the original models unchanged.
- **Plan:** E1 only (main, no-COVID results). S11: GWNet+seas s0 ‖ s1; S12: GWNet+seas s2 ‖ STID+seas s0–s2;
  ~3.5 h each, ~7 GPU h in all; N7 scores them. Not pushed: waiting for approval and quota.
- cpu_tests v6 pushed 14:35 IST (code `0c094be`) with a seasonal train/predict smoke for both models.

## 2026-12-05 · Decision · COVID months dropped from main results; tables rebuilt
- **Why:** user decision. March 2020 – December 2021 follows a different distribution (lockdown, recovery),
  so the main results cover normal operation only: E1 test months Jan 2018 – Feb 2020 (26 months).
  E2/E4 and full-period E1 move to a COVID appendix. Details: `02_decisions_and_setup.md`.
- **Method:** filtering the existing per-month scores. No re-runs, because all methods are causal.
- **Main results (E1, test Jan 2018 – Feb 2020, 90%, all sensors; Winkler h=1 / 4 / 12):**

  | method | GWNet (2 seeds) | STID (3 seeds) | LightGBM (h=4, 12) |
  |---|---|---|---|
  | raw (cov h=12) | 73.8 / 101.8 / 142.1 (0.851) | 74.6 / 100.6 / 138.9 (0.877) | 97.3 / 115.9 (0.881) |
  | split CQR per sensor (cov h=12) | 79.1 / 105.3 / 139.5 (0.897) | 79.8 / 104.8 / 139.9 (0.900) | 102.6 / 121.8 (0.920) |
  | ACI per sensor, delayed | 87.0 / 112.6 / 145.9 | 87.7 / 111.8 / 145.1 | 109.8 / 128.1 |
  | graph-pooled ACI | 86.5 / 111.9 / 143.3 | 87.2 / 111.0 / 144.6 | 109.2 / 126.9 |
  | DtACI (cov h=12) | 79.0 / 106.3 / 142.6 (0.879) | 79.6 / 105.5 / 141.6 (0.878) | 103.4 / 124.3 (0.877) |
  | **quantile tracking** | **73.3 / 98.7 / 129.9** | **73.9 / 98.0 / 129.8** | **96.0 / 113.5** |

  MAE h=1 / 4 / 12: GWNet 12.7 / 16.8 / 22.2, STID 12.8 / 16.6 / 22.0, LightGBM – / 15.8 / 17.9.
- **What changes without COVID:**
  - Quantile tracking is still best everywhere (−9% vs raw at 3 h for GWNet/STID).
  - Split CQR now nearly reaches 90% (0.90 at h=12) and beats both ACI variants on Winkler; per-sensor and
    graph-pooled ACI are worse than the uncalibrated model at h=12 (they reach 90% with wider intervals).
  - Graph pooling still helps ACI, but only 1–2%.
  - Sensors more than 5 pp under target at h=12: raw GWNet 22% (2018) and 44% (2019); split CQR 6% and 16%;
    online methods < 1%.
  - The LightGBM lead shrinks (MAE h=12 17.9 vs 22.2) but remains.

## 2026-12-05 · L2, K6 · LightGBM E1 (h=4, 12); CPU tests v5
- **L2 ran:** Kaggle CPU, code `90b8bdb`, LightGBM E1 horizons 4 and 12 + scoring, 4.8 h (under the 12 h limit).
  Quantile crossing before sorting 39% (test). L1 (h=1, 2) still running.
- **Key numbers** (test 2018–2021, 90%, all sensors), LightGBM E1 vs GWNet E1 (N1, 2 seeds):
  MAE h=4 / 12: 15.3 / 17.7 vs 18.0 / 26.6; raw coverage h=12 0.876 vs 0.801;
  Winkler h=12 after quantile tracking 109.8 vs 154.5 (graph-pooled ACI 134.1 vs 182.9).
- **Lesson:** the LightGBM advantage is not only a COVID effect; it is there in 2018–2021 after training on 2017.
  The neural models see only the last 3 hours; LightGBM also gets yesterday and last week at the target time.
  This matters for the write-up: conformal methods are compared within each model, and the ranking of methods
  (quantile tracking best, graph pooling slightly better than per-sensor ACI) is the same for LightGBM.
- **K6 (`trafficuq-cpu-tests` v5, code `5db8924`):** 34/34 unit tests passed. Both fixes confirmed: the
  fine-tune smoke ran exactly 1 epoch per month for GWNet and STID, and stitching handled the first year. The
  notebook then failed in `aggregate_scores.py` on an empty `dispersion.csv` (only produced by the tiny smoke
  data). Fixed (skip empty files) and tested locally; not re-run on Kaggle because real score folders always
  have dispersion rows and aggregation already runs on them.
- L6 (LightGBM E4, h=4, 12) pushed 13:55 IST into the freed CPU slot.

## 2026-12-05 · S2, N4, L3, L4 · GWNet E1 s2, GWNet E2 s0, STID E2 ×3; STID E1 scored; LightGBM E2
- **S2 ran:** `trafficuq-gpu-s2`, Kaggle T4 x2, 2 parallel queues (GPU 0: gwnet_E1_s2 → stid_E2_s0;
  GPU 1: gwnet_E2_s0 → stid_E2_s1 → stid_E2_s2), wall 4.32 h = **~4.3 GPU h** (estimate 4.7). All exit 0.
  - gwnet_E1_s2: 50 ep (best 45, max_epochs), 226.6 s/ep; MAE h1/h4/h12 12.54/17.23/25.01; cov90 0.913/0.882/0.831
  - gwnet_E2_s0: 50 ep (best 41, max_epochs), 223.8 s/ep; MAE h1/h4/h12 12.07/18.52/30.75; cov90 0.914/0.852/0.760
  - stid_E2_s0: 35 ep (best 25), 51.2 s/ep; MAE 12.53/19.13/32.11; cov90 0.905/0.849/0.743
  - stid_E2_s1: 41 ep (best 31), 51.2 s/ep; MAE 12.38/19.27/31.94; cov90 0.909/0.847/0.761
  - stid_E2_s2: 36 ep (best 26), 51.2 s/ep; MAE 12.75/20.12/32.02; cov90 0.897/0.807/0.725
  - Uncalibrated quick metrics, test period. Predictions stay on Kaggle; scored by N5 (pushed 12:20 IST).
- **N4 ran** (Kaggle CPU, code `5db8924`): all conformal methods on STID E1 s0–s2. STID E1 looks like GWNet E1:
  quantile tracking best (Winkler h=12 153.2 vs raw 176.3), graph pooling 1% better than per-sensor ACI.
- **L3, L4 ran** (Kaggle CPU, code `90b8bdb`; LightGBM E2, horizons 1,2 and 4,12; 3.0 h and 3.2 h, under the
  12 h limit; 2 M training rows, 300 rounds, lr 0.15, 63 leaves, max_bin 63). Quantile crossing before sorting:
  37% (h1,2) and 39% (h4,12) of rows in test.
- **Finding to check:** LightGBM E2 is much better than both neural models after COVID: MAE h=12 17.1 vs
  31.9 (GWNet E2), raw 90% coverage at h=12 0.870 vs 0.750, Winkler h=12 104 vs 179 after quantile tracking.
  Its same-time-last-week/yesterday features follow the 2020 level shift; the neural models only see the last
  3 hours. Checked the feature code for look-ahead: all features are at or before the origin (seasonal lags
  ≥ 84 steps back for h ≤ 12) or calendar of the target time. LightGBM E1 (L1/L2) will show whether the gap
  also exists without COVID.
- Tables and figures rebuilt from C1, N1–N4, L3, L4 (13 runs): `results/tables/`, `results/figures/`.

## 2026-12-05 · S6 · STID-quantile E1, seeds 0, 1, 2
- **Ran:** `trafficuq-gpu-s6`, code `3de49d4`, Kaggle T4 x2 (GPU 0: s0 → s2, GPU 1: s1): **1.04 GPU h** (estimate 1.60).
- stid_E1_s0: 36 ep (best 26, early_stopping), 51.03 s/ep; MAE h1/h4/h12 12.98/18.14/26.99; cov90 0.882/0.862/0.818
- stid_E1_s1: 40 ep (best 30, early_stopping), 52.79 s/ep; MAE h1/h4/h12 12.53/18.06/26.46; cov90 0.905/0.860/0.832
- stid_E1_s2: 32 ep (best 22, early_stopping), 51.04 s/ep; MAE h1/h4/h12 12.81/18.32/26.98; cov90 0.888/0.849/0.816
- Test 2018–2021, uncalibrated quick metrics. Predictions stay on Kaggle; scored by N4.

## 2026-12-05 · K5 · Kaggle CPU tests v4 (E3 code, analysis scripts): 2 bugs found and fixed
- **Ran:** `trafficuq-cpu-tests` v4, code `3de49d4`, Kaggle CPU, 07:37–~09:20 IST.
- **Passed:**
  - 33/33 unit tests, including the month-plan no-leakage test (47 fine-tunes for E1) and graph pooling
    (sparse equals dense).
  - GWNet and STID smoke runs, job-queue test, fine-tune smoke for both models.
- **Bug 1 (would have wasted GPU time):** `finetune_nn.py` read the GPU sessions' common `--epochs 50` as an
  abbreviation of `--epochs-per-month`, so the smoke run fine-tuned 50 epochs per month instead of 1. In S9/S10
  this would have meant ~10× the planned fine-tuning time. Fixed with `allow_abbrev=False` and explicit ignored
  arguments; the smoke test now asserts the epoch count.
- **Bug 2:** `stitch_runs.py` failed on test origins issued before the first listed year (31 Dec 2017 for E1).
  Fixed: the first run covers them. The notebook stopped here, so aggregate_scores.py was not smoke-tested on
  Kaggle (it already ran on the N1–N3 outputs).

## 2026-12-05 · N2, N3 · Conformal methods on GWNet E2 (2019) and E4 (2017–19), test 2020–2021
- **Ran:** Kaggle CPU, code `90b8bdb` (sparse graph pooling). N2: 0.67 h, N3: 0.63 h, two runs scored in parallel
  each, so scoring is now ~4.5× faster than N1 (3.16 h). Read S3/S4 outputs through kernel_sources.
- **Key numbers** (90%, all sensors, mean of 2 seeds; Winkler h=1 / 4 / 12):

  | method | E2 | E4 |
  |---|---|---|
  | raw (cov h=12) | 70.9 / 115.2 / 226.1 (0.750) | 68.0 / 115.3 / 216.3 (0.735) |
  | split CQR per sensor (cov h=12) | 71.3 / 114.6 / 211.7 (0.802) | 68.5 / 113.5 / 204.0 (0.784) |
  | ACI per sensor, delayed | 71.4 / 112.6 / 199.5 | 68.6 / 111.1 / 189.2 |
  | graph-pooled ACI | 71.3 / 111.7 / **193.9** | 68.6 / 109.9 / **183.3** |
  | DtACI (CONTINA-style; cov h=12) | 71.0 / 113.2 / 196.3 (0.872) | 68.3 / 111.0 / 184.2 (0.876) |
  | **quantile tracking** | **70.2 / 109.5 / 179.0** | **67.4 / 107.2 / 168.2** |
  | ACI per sensor, immediate feedback (not deployable) | 71.4 / 109.5 / 170.5 | 68.6 / 107.3 / 160.6 |

- **Lessons:**
  - Graph pooling beats per-sensor ACI by about 3% at 3 h in both COVID splits (1–2% in E1), but quantile
    tracking is better still. The same ranking holds in all three splits.
  - **Assuming immediate feedback overstates ACI** at 3 h by about 15% in Winkler score (170 vs 200 in E2). The
    delay-aware evaluation matters.
  - In 2020, 53% (E2) and 83% (E4) of sensors are more than 5 pp under target with raw intervals; split CQR still
    leaves 41–68%. Per-sensor online methods: < 1%.
  - E4's longer history gives slightly narrower intervals and better Winkler scores than E2, but worse raw
    calibration in 2020.

## 2026-12-05 · S3, S4 · GWNet-quantile E2 s1/s2 and E4 s0/s1
- **S3** (`trafficuq-gpu-s3`, code `248d0cc`, T4 x2, 2 parallel): **3.33 GPU h**. Both seeds ran all 50 epochs
  (best 48, 46), 224–234 s/epoch.
- **S4** (`trafficuq-gpu-s4`, code `b88d3af`: the dataset version when it was pushed; same training code): **9.88 GPU h**.
  Early stopping at epochs 40 and 46 (best 30, 36), 727–767 s/epoch. The 630-minute guard was not needed.
- **Test 2020–2021**, uncalibrated, h=1 / 4 / 12:

  | run | MAE | 90% coverage |
  |---|---|---|
  | E2 s1 | 12.18 / 19.21 / 32.88 | 0.898 / 0.823 / 0.725 |
  | E2 s2 | 12.38 / 18.52 / 30.91 | 0.914 / 0.874 / 0.773 |
  | E4 s0 | 11.87 / 18.48 / 31.17 | 0.887 / 0.816 / 0.722 |
  | E4 s1 | 11.75 / 18.17 / 29.60 | 0.906 / 0.823 / 0.746 |

- **Lessons:**
  - The COVID test years break the uncalibrated intervals much more than E1's drift does (90% coverage 0.72–0.77
    at 3 h).
  - More history (E4) improves MAE only slightly.
  - Predictions stay on Kaggle (read by N2/N3 through kernel_sources); only small files were downloaded.

## 2026-12-05 · Overnight: S3, S4, C1 v2, N1 done; C2 killed at 12 h; fixes for speed
- **N1** (Kaggle CPU, code `248d0cc`, 3.16 h): GWNet E1 s0 and s1 scored with all 9 methods. First valid test of
  graph-pooled ACI. 90% interval, all sensors, test 2018–2021, mean of 2 seeds:

  | method | cov h=1 / 4 / 12 | width h=4 | Winkler h=1 / 4 / 12 | sensors > 5 pp under, h=4 (2018 → 2021) |
  |---|---|---|---|---|
  | raw | 0.898 / 0.856 / 0.801 | 63.4 | 73.6 / 111.3 / 181.7 | 11% → 55% |
  | split CQR, per sensor | 0.894 / 0.876 / 0.854 | 76.2 | 82.6 / 117.8 / 177.5 | 5% → 38% |
  | ACI, global | 0.899 at every h | 71.0 | 73.5 / 109.3 / 171.8 | 8–11% |
  | ACI, per sensor (delayed) | 0.899 at every h | 82.5 | 97.2 / 131.4 / 187.1 | < 1% |
  | graph-pooled ACI | 0.899 at every h | 81.6 | 96.9 / 130.8 / 182.9 | < 1% |
  | DtACI (CONTINA-style) | 0.895 / 0.890 / 0.876 | 83.2 | 82.3 / 117.9 / 174.2 | < 1.3% |
  | **quantile tracking** | 0.899 at every h | **72.8** | **72.9 / 106.5 / 154.5** | < 1% |

  - Drift: uncalibrated coverage at 60 min falls from 0.886 (2018) to 0.834 (2021). Static split CQR does not fix
    it (0.855 in 2021).
  - Tuning picked graph pooling (0.25 neighbour, 0.25 global) over none. It is marginally better than per-sensor
    ACI (Winkler −0.5% at h=4, −2.3% at h=12), but **far behind quantile tracking**.
  - Per-sensor ACI-type methods produce infinite intervals 1.5% of the time; capped at the sensor's training
    maximum, these inflate their width.
  - DtACI with delayed feedback under-covers at long horizons.
- **C1 v2** (CPU, 2.67 h): seasonal-naive with the fixed scorer. Split CQR over-covers (0.92–0.96); online methods
  reach 0.90. For this weak model, DtACI and quantile tracking have the best Winkler score at short horizons.
- **S3, S4:** GWNet E2 s1/s2 and E4 s0/s1 finished; details in the next entry.
- **C2 (LightGBM E1) was killed at the 12 h CPU limit.** It produced no output, because step output was only
  printed at the end. Cause: 28 models × up to 600 trees, and 100M prediction rows per horizon for E1. C3/C4
  will hit the limit too.
  - Fix: lighter config (2M rows, 300 rounds, lr 0.15, 63 leaves, 63 bins); each split split into two
    sessions by horizon (L1–L6); step logs streamed to files that survive a kill.
- **Scoring speed:** graph-pooled ACI used 70% of scoring time (dense 716×716 products per step). The road graph
  has ~25 neighbours per sensor, so a sparse matrix gives the same result with ~28× fewer operations (test
  added).

## 2026-12-04 · S1 · Graph WaveNet-quantile, E1 (train 2017 Jan–Oct), seeds 0 ‖ 1
- **Ran:** `trafficuq-gpu-s1`, code `9eea0a1`, Kaggle **T4 x2, 2 parallel runs** (one per GPU), AMP, max 50 epochs,
  patience 10. Session 11,636 s = **3.23 GPU hours** (estimate 3.45). Queued ~3 h, then ran alongside S4.
- **Training:**
  - s0: 42 epochs, early stop, best epoch 32, val pinball 5.344, 243 s/epoch.
  - s1: **50 epochs (hit the cap), best epoch 48**, val pinball 5.221, 223 s/epoch.
  - Test prediction 497 s per seed. Outputs 11 GB, on the SSD at `kaggle_outputs/gpu_S1/20261204-193658`.
- **Key numbers** (uncalibrated quick metrics, test 2018–2021, all sensors; s0 / s1):
  - MAE: h=1 12.71 / 12.45; h=12 27.11 / 26.01. Seasonal-naive h=1 MAE is 21–24, so GWNet's is about 45% lower.
  - Uncalibrated 90% coverage: h=1 0.898 / 0.899; h=12 0.804 / 0.798, against 0.869 / 0.863 on validation.
    80% coverage: h=12 0.688 / 0.680.
- **Lessons:**
  - Uncalibrated intervals are well calibrated at 15 min but under-cover more as the horizon grows, and more in
    test than in validation. That is the drift that conformal correction is meant to fix.
  - Seed 1 was still improving at epoch 50, so the 50-epoch cap may slightly limit E1; keep the cap for
    comparability and note it.
  - Two parallel GWNet runs on T4 x2 cost 3.23 quota hours for 2 models, as K2 predicted.

## 2026-12-04 · C1 (v1) · Seasonal-naive E1/E2/E4 + all conformal methods: ran, scoring flaw found
- **Ran:** `trafficuq-cpu-c1` v1, code `10d13b7`, Kaggle CPU, 15:22–~17:55 IST, 2.55 h session (0 GPU hours).
  It ran in parallel with GPU session S4. Seasonal-naive fit and predict: 62–111 s per split. Scoring: 74 min (E1, 4 test
  years) and 37 min (E2, E4). Downloaded to `kaggle_outputs/cpu_C1/20261204-175855` on the SSD; small files in
  `results/kaggle_runs/c1_snaive_v1/`.
- **Valid numbers (seasonal-naive, 90% interval, all sensors):**
  - Raw coverage: 0.87–0.89 (E1, 2018–21) and 0.90–0.91 (E2, E4, 2020–21).
  - Point error: h=1 MAE 23.1 / 24.3 / 21.3 / 22.4 (2018 / 2019 / 2020 / 2021); CRPS 15.5 / 16.3 / 14.6 / 15.2.
  - Split CQR over-covers in test: E1 0.92–0.93; E2, E4 0.96. December calibration residuals are wider than in later
    months.
  - Delay-aware ACI (global or per sensor) and quantile tracking hit 0.900 every year.
  - DtACI with delayed feedback under-covers at h=4 (0.88–0.89).
  - Sensors > 5 pp under target, E1 h=1: raw 8–15%, split 3–7%, global ACI 7–12%, per-sensor online methods < 1%.
- **Flaw 1 – infinite intervals:** per-sensor ACI, DtACI and graph ACI produce infinite intervals 2–4% of the
  time (alpha_t ≤ 0), plus empty ones (DtACI). Split CQR also gives an infinite interval for sensors with too few
  calibration points. Mean width and Winkler score became inf/−inf, so efficiency cannot be compared.
- **Flaw 2 – graph tuning was invalid:** every grid point scored inf, so the tuner picked the first entry (0, 0) by
  default. The graph-pooled ACI results in v1 are therefore plain per-sensor ACI, and the hypothesis is untested.
- **Other:** the quantile-tracker step was tuned at the top of its grid (0.02), so the grid was too narrow.
- **Fix (score_conformal.py, conformal.py::bound_intervals):**
  - Clip every interval to [0, the sensor's training maximum] before tuning and scoring: infinite counts as the
    whole plausible range, empty as zero width. Shares of infinite and empty intervals are recorded.
  - Group months and years by target time (v1 used the origin time, which put up to 12 origins into the previous
    month).
  - Widen the QT grid to 0.005–0.1.
  - New unit test. C1 must be re-scored (v2).

## 2026-12-04 · K4 · Kaggle CPU tests v3: metrics, conformal methods, baseline + scoring pipeline
- **Ran:** `trafficuq-cpu-tests` v3, code `1fb6133` (pushed 14:58 IST). pytest (data, metrics, conformal incl.
  synthetic drift), GWNet/STID smoke, job-queue test, and an end-to-end smoke pipeline on E1 (first 400
  val/calib/test origins): seasonal-naive, LightGBM (20k rows, 20 rounds), scorer with all 9 methods, h = 1, 4.
- **Where:** Kaggle CPU (0 GPU hours). **Time:** pytest 11 s; pipeline 80 s (seasonal-naive 5 s, LightGBM 34 s,
  scoring 20 s per run).
- **Key numbers:** **29/29 tests pass**, including the synthetic drift test: static split CQR under-covers after a
  variance doubling; global/per-node ACI, graph-pooled ACI, DtACI and quantile tracking return to 80% ± 4 pp,
  with delay 1 and delay 4. All 9 methods score. Smoke only (4 days of January 2018, not a result): seasonal-naive
  raw 90% interval covers 62.6% at 15 min; after conformal methods 84–87%.
- **Went wrong / fixed:** one harmless RuntimeWarning (mean of an all-missing row in CRPS); changed to `np.mean`,
  which gives the same NaN without the warning.

## 2026-12-04 · K3 · Kaggle CPU tests v2 (per-GPU job queues) + S4/S1 launched
- **Ran:** `trafficuq-cpu-tests` v2, code `9eea0a1`: pytest, smoke run of both models, and a queue test of
  `scripts/run_parallel.py` (3 tiny STID jobs: 2 on queue "0", 1 on queue "1", CPU).
- **Where:** Kaggle CPU (0 GPU hours). **Time:** ~10 min wall; queue test 26.8 s.
- **Key numbers:** pytest 10/10; smoke OK; queue test OK: q0_b started at 14.5 s, when q0_a ended
  (sequential on one queue), while q1_a ran in parallel from 0 s.
- **GPU sessions launched (approved schedule, `docs/03_gpu_schedule.md`):**
  - **S4** pushed 14:10 IST: GWNet E4 s0 ‖ s1, T4 x2, 2 parallel runs, max 50 epochs, patience 10, 630-min cap. Running.
  - **S1** pushed 14:33 IST: GWNet E1 s0 ‖ s1, T4 x2, 2 parallel runs. **Queued** while S4 runs; this tests
    whether Kaggle allows two GPU sessions at once (K2 also waited >1 h in the queue alone, so a queue
    by itself is not proof of a limit).
  - Quota at 14:33: 1.21 h used of 30 h (week ends 05:30 IST).

## 2026-12-04 · K2 · Kaggle GPU timing run: single vs two parallel runs, GWNet and STID
- **Ran:** notebook `kaggle/notebooks/gpu_timing.py` (kernel `trafficuq-gpu-timing` v1), code `b88d3af`.
  2 epochs per run, batch 64, LargeST GWNet / STID-paper hyperparameters, AMP fp16 unless noted.
  A: GWNet E1 s0 alone (+ predict val/calib/full test). A32: same in fp32. B: GWNet E1 s1 ‖ GWNet E2 s0.
  C: STID E1 s0 alone (+ full test). D: STID E1 s1 ‖ STID E2 s0. (‖ = parallel, one process per GPU.)
- **Where:** Kaggle **GPU T4 x2** (2 × Tesla T4, 15.6 GB each; 4 CPU cores, 33.7 GB RAM; torch 2.11+cu130).
  Parallel runs: 1 (A, A32, C) and 2 (B, D).
- **Time:** queued ~12:16 IST, session 48.5 min (2,907 s). **GPU quota used: 0.82 h** (0.00 → 0.82 h).
- **Key numbers** (`results/kaggle_runs/k2_gpu_timing/k2_timing.csv`):

  | run | mode | s/epoch train + val | GPU mem |
  |---|---|---|---|
  | GWNet E1 s0 | alone, AMP | 217 + 9.6 | 6.0 GB |
  | GWNet E1 s0 | alone, fp32 | 513 + 20.2 | 10.8 GB |
  | GWNet E1 s1 / E2 s0 | 2 parallel, AMP | 225 + 9.7 / 205 + 9.0 | 6.0 GB each |
  | STID E1 s0 | alone, AMP | 50.5 + 2.3 | 1.6 GB |
  | STID E1 s1 / E2 s0 | 2 parallel, AMP | 50.6 + 2.4 / 46.5 + 2.2 | 1.6 GB each |

  Full E1 test prediction (140,245 origins × 4 horizons × 716 × 7 quantiles, float16, 5.6 GB): GWNet 477 s, STID 123 s.
  Data copy to local disk: 5.9 s. After 2 epochs (not a result, sanity only): calib MAE at 60 min, GWNet 22.5,
  STID 18.6; raw 90% coverage at 60 min 0.85–0.93.
- **Learned:**
  - **Two runs in parallel cost no per-epoch speed** (GWNet +3%, STID 0%), so T4 x2 doubles throughput.
  - **Quota is per session hour, not per GPU**: 48.5 min session → 0.82 h.
  - AMP is 2.3× faster than fp32 for GWNet with similar loss; all GPU runs use AMP.
  - STID is ~4.4× faster per epoch than GWNet and, after 2 epochs, already has lower validation loss.
  - The GPU sessions read the data fast (5.9 s copy); the slow read in K1 was a CPU-session effect.
  - Harmless warnings: notebook cells lack `id` fields (fixed in the builder).
- **Next:** schedule in `docs/03_gpu_schedule.md`, awaiting approval.

## 2026-12-04 · K1 · Kaggle CPU: unit tests + smoke run of GWNet/STID-quantile
- **Ran:** notebook `kaggle/notebooks/cpu_tests.py` (kernel `trafficuq-cpu-tests` v1); code commit `b88d3af`,
  private datasets `trafficuq-sd-data` + `trafficuq-code`. Smoke: E1, seed 0, 1 epoch × 3 batches, 64 eval origins.
- **Where:** Kaggle **CPU** session (no accelerator; 0 GPU hours). **Time:** about 8 min wall (12:08–12:16 IST).
- **Key numbers:** pytest 10/10 passed (3.4 s). GWNet and STID both train, predict and give monotone
  quantiles, no NaN; prediction array (64, 4 horizons, 716, 7 quantiles).
  CPU session measured: 4 cores, 33.7 GB RAM, 20.9 GB free in /kaggle/working, Python 3.13, torch 2.11.
- **Learned / went wrong:**
  - GWNet's setup took 283 s vs 5 s for STID run right after: the first read of `flow.npy` from the
    `/kaggle/input` mount is slow. Fix: the setup cell now copies the data to local disk once (timed).
  - Kaggle unpacks the uploaded code tarball into a folder; setup cell handles both forms.
  - A local MPS smoke run on the Mac stalled in swap (8 GB) and was stopped; per the new plan, all runs,
    including checks, are on Kaggle.

## 2026-12-04 · D2 · Build the San Diego 15-min dataset, 2017–2021
- **Ran:** `scripts/build_sd_dataset.py` (build), `scripts/describe_splits.py` (split summary),
  `pytest tests/` (10 tests, all pass). New package `src/trafficuq/` (`aggregate.py`, `data.py`). No model, no seed.
- **Where:** Mac (M2, 8 GB). **Time:** build 45 s; splits 4 s; tests 1.6 s.
- **Output** (git-ignored, `data/processed/sd/`, 605 MB): `flow.npy` float32 (175,296 × 716), NaN = missing;
  `n_obs.npy` (observed 5-min values per 15-min bin, 0–3); `time.npy`; `calendar.csv` (year, month, day,
  time-of-day 0–95, day-of-week, US federal holiday: 52 days); `adj.npy` (716 × 716, as LargeST gives it,
  17,319 off-diagonal edges + self-loops); `meta.csv`; `panel.npy` (633 stable sensors); `build_info.json`.
- **Method:** 15-min value = mean of the observed 5-min values in the bin, rounded (LargeST's
  `resample('15T').mean().round(0)`), unit veh per 5 min. A bin is missing only if all three 5-min values are
  missing (partial bins: 0.01–0.04%). Missing stays NaN; no `fillna(0)`.
- **Check:** after setting NaN to 0, our 2019 data is **identical** to LargeST's own processing
  (max abs difference 0, same index), so results stay comparable with the LargeST paper.
- **Key numbers** (15-min, all 716 sensors / stable 633-sensor panel):

  | year | missing % | missing % (panel) | mean flow | mean flow (panel) |
  |---|---|---|---|---|
  | 2017 | 2.69 | 0.013 | 250.5 | 252.0 |
  | 2018 | 1.36 | 0.014 | 252.3 | 253.5 |
  | 2019 | 2.15 | 0.027 | 249.7 | 252.1 |
  | 2020 | 4.09 | 0.012 | 202.5 | 203.0 |
  | 2021 | 6.03 | 0.012 | 233.3 | 233.2 |

- **Splits** (`trafficuq.data.SPLITS`; 12 steps in → 12 out; a sample belongs to a period if all 12 targets do;
  details in `results/data_inspection/d2_splits.csv`):

  | split | train | val | calib | test | train samples | test samples |
  |---|---|---|---|---|---|---|
  | E1 | 2017-01…10 | 2017-11 | 2017-12 | 2018-01…2021-12 | 29,161 | 140,245 |
  | E2 | 2019-01…10 | 2019-11 | 2019-12 | 2020-01…2021-12 | 29,161 | 70,165 |
  | E4 | 2017-01…2019-10 | 2019-11 | 2019-12 | 2020-01…2021-12 | 99,241 | 70,165 |

  Global z-score scaler fitted on each train period's observed values: mean ≈ 252, std ≈ 183 in all three.
- **Learned / open points:**
  - The stable panel is almost free of gaps (≤0.03% missing), so panel results will isolate calibration drift
    from sensor dropout.
  - **Both calibration months are December**, with holidays and ~5% lower mean flow than training
    (240 vs 252 in E1). A single, atypical calibration month could bias static CQR. To test in E3:
    calibrate on Nov+Dec vs Dec only.
  - DST: the spring-forward hour is in the index but empty; the autumn fall-back hour holds one hour
    (LargeST's local-time index has no duplicate). Left as is, documented.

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
