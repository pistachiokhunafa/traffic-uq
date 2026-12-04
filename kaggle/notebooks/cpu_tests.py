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
json.dump(smoke, open(f"{OUT}/smoke_result.json", "w"), indent=1)
assert all(v["returncode"] == 0 and v["quantiles_monotone"] and not v["any_nan"] for v in smoke.values())
