# GPU schedule (Kaggle "GPU T4 x2"), approved 2026-12-04

Based on the K2 timing run (`results/kaggle_runs/k2_gpu_timing/`). Every session runs two independent
jobs, one per T4 (separate processes, `CUDA_VISIBLE_DEVICES=0/1`, separate output folders). Jobs on the
same GPU run one after another ("s0 → s1"). One GPU session at a time.

## Measured (K2, code `b88d3af`, AMP fp16, batch 64)
| model | split | s / epoch (train + val) | GPU memory | predict full test |
|---|---|---|---|---|
| GWNet | E1 / E2 (29,161 train samples) | 234 | 6.0 GB | 477 s (E1, 4 years) |
| GWNet | E4 (99,241, scaled ×3.40) | 774 (estimate) | 6.0 GB | ~240 s |
| STID | E1 / E2 | 53 | 1.6 GB | 123 s (E1) |
| STID | E4 (scaled) | 175 (estimate) | 1.6 GB | ~62 s |

- Two runs in parallel: same s/epoch as one run alone (GWNet 234 vs 227; STID 53 vs 53), so **2× throughput**.
- fp32 instead of AMP: 533 s/epoch for GWNet (2.3× slower), similar loss after 2 epochs, so we use AMP.
- Quota: K2 session 48.5 min → **0.82 quota hours**, i.e. 1 quota hour per session hour, not per GPU.

## Runs needed (3 seeds per plan §5.5)
Core: E1, E2, E4 × {GWNet, STID} × seeds {0,1,2} = 18 trainings. E3 (repair strategies), neural parts,
1 seed: yearly retrain (new trainings on 2018 and 2020; the 2019 model is E2) and monthly fine-tuning
(5 epochs on the previous month, 47 months for E1, 23 for E2). The conformal methods of E3 run on CPU.

## Schedule, recommended setting: max 50 epochs, early stopping patience 10
Hours are **worst case** (every run reaches 50 epochs), plus 0.05 h start-up per session.

| session | GPU 0 | GPU 1 | hours |
|---|---|---|---|
| S1 | GWNet E1 s0 | GWNet E1 s1 | 3.45 |
| S2 | GWNet E1 s2 | GWNet E2 s0 | 3.45 |
| S3 | GWNet E2 s1 | GWNet E2 s2 | 3.38 |
| S4 | GWNet E4 s0 | GWNet E4 s1 | 10.88 |
| S5 | GWNet E4 s2 | STID E4 s0 → s1 → s2 | 10.88 |
| S6 | STID E1 s0 → s2 | STID E1 s1 | 1.60 |
| S7 | STID E2 s0 → s1 | STID E2 s2 | 1.57 |
| S8 (E3) | GWNet retrain 2018 | GWNet retrain 2020 | 3.38 |
| S9 (E3) | STID retrain 2018 → fine-tune E1 | STID retrain 2020 → fine-tune E2 | 1.08 |
| S10 (E3) | GWNet fine-tune E1 (47 months) | GWNet fine-tune E2 (23 months) | 1.64 |

| experiment | GPU hours (worst case) |
|---|---|
| E1 (GWNet + STID, 3 seeds) | 9.3 |
| E2 (GWNet + STID, 3 seeds) | 6.3 |
| E4 (GWNet + STID, 3 seeds) | 21.8 |
| E3 neural parts (1 seed) | 6.1 |
| **total** | **41.3 h** (early stopping will usually cut this; estimate 28–35 h) |

Notes:
- E4 GWNet runs take ~10.9 h, close to the 12 h session limit: they get a time guard
  (`--max-train-minutes 630`) that stops training and still writes predictions.
- Output per session must stay under 20.9 GB (`/kaggle/working`): largest is S6 (3 STID E1 test
  prediction files, 3 × 5.6 GB = 16.9 GB). Predictions are float16 for horizons 1, 2, 4, 12 (15, 30, 60, 180 min).
- Downloads to the SSD: about 70 GB of prediction files for the core runs.

## Fit against the free quota
- Current quota week ends Sat 2026-12-05 00:00 UTC (05:30 IST) with **29.2 h unused**, which would expire.
  One 10.9 h session (S4) fits before then if launched by ~18:30 IST.
- **With S4 tonight:** week of 5–11 Dec needs S1–S3, S5–S9 = 28.8 h of 30 h; S10 (1.6 h) moves to the
  following week or fits if early stopping saves time. **No purchase needed.**
- **Without tonight:** 41.3 h worst case over two quota weeks (30 + 11.3). Done in one week would need
  **~11–12 extra GPU hours**.

## Alternative: LargeST protocol (max 100 epochs, patience 30)
Worst case **69.4 h** for E1/E2/E4 alone (GWNet E4 runs take ~21.6 h each and must resume across two
sessions), about **80 h** with E3: three free quota weeks, or about **50 extra GPU hours** to finish in one week.

## Revisions (2026-12-04 evening)
- Kaggle allows **2 GPU sessions at once** (a third push is refused). S1 and S4 ran together; S3 followed S1.
- **S2 and S7 merged** into one session (GPU 0: GWNet E1 s2 → STID E2 s0; GPU 1: GWNet E2 s0 → STID E2 s1 → s2),
  ~4.7 h, output ~16.8 GB. S6 cannot join too: the output would be ~34 GB, over the 20.9 GB disk.
- **E3 defined in code:** splits R18 (train 2018 Jan–Oct, test 2019) and R20 (train 2020 Jan–Oct, test 2021)
  for yearly retraining; `scripts/finetune_nn.py` for monthly fine-tuning (5 epochs on the previous month,
  lr ×0.1, cumulative; the first test month uses the base model). S9 needs S6 + S2 outputs, S10 needs S1 + S2
  outputs (read through kernel_sources).
- Order from here: S2(+S7) → S6 → S5 → S8 → S9 → S10.
