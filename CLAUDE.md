# CLAUDE.md

## Working rule
After every experiment step, update the log and results files, commit, and push to `main`.

## What to update each step
- `docs/EXPERIMENT_LOG.md`: one dated entry per step, **newest at the top**. Each entry: what was run
  (experiment ID such as E1/E2, model, settings, seed), where it ran (Kaggle GPU or CPU), how long it
  took, the key numbers, and what we learned or what went wrong.
- `results/results_summary.md` and `results/results_summary.csv`: summary table, updated as each run
  finishes. Figures as PNG in `results/figures/`.
- `docs/STATUS.md`: short: done / running now / next, plus Kaggle GPU hours used this week.

## Git
- Never commit raw or processed data, checkpoints, or the virtual environment (see `.gitignore`).
  Only code, logs, small CSVs and figures go to GitHub.
- Clear commit messages, e.g. `E1: STID-quantile results 2018-2021`; push right away.

## Environment (see docs/02_decisions_and_setup.md)
- Repo lives on an ExFAT SSD at `/Volumes/T7 Shield/traffic-uq/traffic-uq`; venv at
  `/Volumes/T7 Shield/traffic-uq/.venv` (Python 3.11). Mac: base M2, 8 GB RAM. Load data per year, float32.
- All experiments run on Kaggle (GPU and CPU sessions); the Mac prepares and pushes notebooks, fetches outputs
  and updates GitHub. Kaggle staging and downloaded outputs live outside the repo, in `/Volumes/T7 Shield/traffic-uq/`.
- Reused code keeps its licence header and is listed in `CREDITS.md`.

## Layout
- Final paper: `reports/paper/paper.tex` (built PDF `paper.pdf`); explainer notes in `reports/notes/`;
  older reports in `reports/archive/`. Project overview: `README.md`.
