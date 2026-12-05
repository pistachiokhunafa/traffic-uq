# %% [markdown]
# ## CPU: unit tests and session limits
# Runs the test suite against the processed data and a tiny smoke run of both neural models (no GPU
# quota). Also records the CPU session's
# cores, RAM and disk in system_info.json.

# %%
t0 = time.time()
r = sh(f"cd {CODE} && PYTHONDONTWRITEBYTECODE=1 {sys.executable} -m pytest -q -p no:cacheprovider tests")
res = {"code_commit": COMMIT, "returncode": r.returncode, "tail": (r.stdout + r.stderr).strip().splitlines()[-3:],
       "seconds": round(time.time() - t0, 1)}
json.dump(res, open(f"{OUT}/tests_result.json", "w"), indent=1)
print(res)
assert r.returncode == 0, "tests failed"

# %% [markdown]
# ## CPU smoke test of the neural training script (tiny: 3 batches, 64 eval origins)
# Catches code errors before GPU quota is spent. Not an experiment; outputs are deleted.

# %%
smoke = {}
for m in ("gwnet", "stid"):
    t = time.time()
    r = sh(f"cd {CODE} && PYTHONDONTWRITEBYTECODE=1 {sys.executable} scripts/train_nn.py --model {m} --data {DATA} "
           f"--split E1 --seed 0 --out /tmp/smoke_{m} --epochs 1 --max-train-batches 3 --max-eval-origins 64 "
           f"--pred-parts calib --device cpu")
    import numpy as np
    p = np.load(f"/tmp/smoke_{m}/pred_calib.npy").astype("float32")
    smoke[m] = {"returncode": r.returncode, "seconds": round(time.time() - t, 1), "pred_shape": list(p.shape),
                "quantiles_monotone": bool((np.diff(p, axis=-1) >= 0).all()), "any_nan": bool(np.isnan(p).any()),
                "summary": json.load(open(f"/tmp/smoke_{m}/summary.json"))}
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "summary"} for k, v in smoke.items()}, indent=1))
# seasonal inputs (yesterday / last week +-30 min, holiday and missing flags): train + predict smoke
for m in ("gwnet", "stid"):
    t = time.time()
    r = sh(f"cd {CODE} && PYTHONDONTWRITEBYTECODE=1 {sys.executable} scripts/train_nn.py --model {m} --data {DATA} "
           f"--split E1 --seed 0 --out /tmp/smoke_seas_{m} --epochs 1 --max-train-batches 3 --max-eval-origins 64 "
           f"--pred-parts calib --device cpu --inputs seasonal")
    p = np.load(f"/tmp/smoke_seas_{m}/pred_calib.npy").astype("float32")
    smoke[f"seas_{m}"] = {"returncode": r.returncode, "seconds": round(time.time() - t, 1), "pred_shape": list(p.shape),
                          "quantiles_monotone": bool((np.diff(p, axis=-1) >= 0).all()), "any_nan": bool(np.isnan(p).any()),
                          "summary": json.load(open(f"/tmp/smoke_seas_{m}/summary.json"))}
    assert json.load(open(f"/tmp/smoke_seas_{m}/config.json"))["inputs"] == "seasonal"
json.dump(smoke, open(f"{OUT}/smoke_result.json", "w"), indent=1)
# E3 fine-tuning smoke: continue the smoke runs for 3 months (2 fine-tunes, 2 batches each)
for m in ("gwnet", "stid"):
    t = time.time()
    r = sh(f"cd {CODE} && PYTHONDONTWRITEBYTECODE=1 {sys.executable} scripts/finetune_nn.py --base-run /tmp/smoke_{m} "
           f"--data {DATA} --out /tmp/smoke_ft_{m} --max-months 3 --origins-from-split --max-train-batches 2 "
           f"--epochs-per-month 1 --epochs 50")
    smoke[f"ft_{m}"] = {"returncode": r.returncode, "seconds": round(time.time() - t, 1),
                        "log": [json.loads(l) for l in open(f"/tmp/smoke_ft_{m}/log.jsonl")]}
    assert r.returncode == 0
    assert all(len(x.get("ft_pinball_by_epoch", [0])) == 1 for x in smoke[f"ft_{m}"]["log"]), "--epochs leaked into --epochs-per-month"
json.dump(smoke, open(f"{OUT}/smoke_result.json", "w"), indent=1)
assert all(v["returncode"] == 0 and v["quantiles_monotone"] and not v["any_nan"] for k, v in smoke.items() if not k.startswith("ft_"))

# %% [markdown]
# ## CPU test of the per-GPU job queues in run_parallel.py
# Three tiny jobs: two on queue "0" (must run one after another), one on queue "1" (in parallel).

# %%
t = time.time()
jobs = ["0|q0_a|--model stid --seed 0", "0|q0_b|--model stid --seed 1", "1|q1_a|--model stid --seed 2"]
args = " ".join(f'--job "{j}"' for j in jobs)
r = sh(f'cd {CODE} && {sys.executable} scripts/run_parallel.py --phase QTEST --out-root /tmp/qtest '
       f'--common "--data {DATA} --split E1 --epochs 1 --max-train-batches 3 --max-eval-origins 64 '
       f'--pred-parts calib --device cpu" {args}')
w = json.load(open("/tmp/qtest/QTEST_wall.json"))
q = w["jobs"]
sequential_ok = q["q0_b"]["start_offset_s"] >= q["q0_a"]["start_offset_s"] + q["q0_a"]["wall_s"] - 1
parallel_ok = q["q1_a"]["start_offset_s"] < q["q0_a"]["wall_s"]
res_q = {"returncode": r.returncode, "n_parallel": w["n_parallel"], "n_jobs": w["n_jobs"],
         "sequential_ok": sequential_ok, "parallel_ok": parallel_ok, "jobs": q, "seconds": round(time.time() - t, 1)}
print(json.dumps(res_q, indent=1))
json.dump(res_q, open(f"{OUT}/queue_test.json", "w"), indent=1)
assert r.returncode == 0 and sequential_ok and parallel_ok and w["n_parallel"] == 2

# %% [markdown]
# ## CPU smoke test of the baseline + scoring pipeline (tiny; outputs deleted)
# seasonal-naive and a tiny LightGBM on E1 (first 400 val/calib/test origins), then every conformal method.

# %%
t = time.time()
cmds = [
    f"scripts/seasonal_naive.py --data {DATA} --split E1 --out /tmp/pipe/snaive --limit-origins 400",
    f"scripts/lgbm_quantile.py --data {DATA} --split E1 --out /tmp/pipe/lgbm --limit-origins 400 "
    f"--max-train-rows 20000 --val-rows 5000 --rounds 20 --chunk-origins 200",
    f"scripts/score_conformal.py --data {DATA} --run /tmp/pipe/snaive --out /tmp/pipe/score_snaive --horizons 1,4",
    f"scripts/score_conformal.py --data {DATA} --run /tmp/pipe/lgbm --out /tmp/pipe/score_lgbm --horizons 1,4",
    f"scripts/stitch_runs.py --data {DATA} --out /tmp/pipe/stitched --year 2018=/tmp/pipe/snaive --year 2019=/tmp/pipe/lgbm",
    f"scripts/aggregate_scores.py --in /tmp/pipe --out {OUT}/aggregate_smoke",
]
pipe = {}
for c in cmds:
    tc = time.time()
    r = sh(f"cd {CODE} && PYTHONDONTWRITEBYTECODE=1 {sys.executable} {c}")
    pipe[c.split()[0]] = pipe.get(c.split()[0], []) + [{"rc": r.returncode, "s": round(time.time() - tc, 1)}]
    assert r.returncode == 0, c
import pandas as pd
m = pd.read_csv("/tmp/pipe/score_snaive/monthly.csv")
pipe["methods_scored"] = sorted(m.method.unique().tolist())
pipe["snaive_h1_cov90_by_method"] = m[(m.h == 1) & (m.alpha == 0.1) & (m.panel == "all")].groupby("method")["cov"].mean().round(3).to_dict()
pipe["seconds"] = round(time.time() - t, 1)
print(json.dumps(pipe, indent=1))
json.dump(pipe, open(f"{OUT}/pipeline_smoke.json", "w"), indent=1)
assert len(pipe["methods_scored"]) == 9
