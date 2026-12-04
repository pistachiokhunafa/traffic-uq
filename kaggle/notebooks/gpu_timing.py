# %% [markdown]
# ## GPU timing run (T4 x2): single run vs two runs in parallel, 2 epochs each
# A  GWNet E1 s0 alone on GPU 0 (fp16 AMP), then predict val+calib+test (full E1 test, to time it)
# A32 GWNet E1 s0 alone on GPU 0, fp32 (is AMP worth it?)
# B  GWNet E1 s1 on GPU 0 + GWNet E2 s0 on GPU 1, in parallel (AMP)
# C  STID E1 s0 alone on GPU 0 (AMP), then predict val+calib+test
# D  STID E1 s1 on GPU 0 + STID E2 s0 on GPU 1, in parallel (AMP)
# Each run writes to its own folder under /kaggle/working/runs/<phase>/<run>/. Prediction arrays are
# deleted at the end (sizes recorded) to keep the output small.

# %%
sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv")
RUNS = f"{OUT}/runs"
COMMON = f"--data {DATA} --epochs 2 --patience 100"
def phase(name, jobs, common=COMMON):
    args = " ".join(f'--job "{j}"' for j in jobs)
    t = time.time()
    r = sh(f'cd {CODE} && {sys.executable} scripts/run_parallel.py --phase {name} '
           f'--out-root {RUNS}/{name} --common "{common}" {args}')
    print(f"phase {name}: {time.time() - t:.0f}s, rc={r.returncode}")
    return r.returncode

T0 = time.time()
phase("A", ["0|gwnet_E1_s0|--model gwnet --split E1 --seed 0 --amp --pred-parts val,calib,test"])
phase("A32", ["0|gwnet_E1_s0_fp32|--model gwnet --split E1 --seed 0 --pred-parts calib"])
phase("B", ["0|gwnet_E1_s1|--model gwnet --split E1 --seed 1 --amp --pred-parts calib",
            "1|gwnet_E2_s0|--model gwnet --split E2 --seed 0 --amp --pred-parts calib"])
phase("C", ["0|stid_E1_s0|--model stid --split E1 --seed 0 --amp --pred-parts val,calib,test"])
phase("D", ["0|stid_E1_s1|--model stid --split E1 --seed 1 --amp --pred-parts calib",
            "1|stid_E2_s0|--model stid --split E2 --seed 0 --amp --pred-parts calib"])
TOTAL = time.time() - T0

# %%
report = {"code_commit": COMMIT, "system": SYS, "total_s": round(TOTAL, 1), "phases": {}, "runs": {}, "pred_sizes_gb": {}}
for w in glob.glob(f"{RUNS}/*/*_wall.json"):
    j = json.load(open(w)); report["phases"][j["phase"]] = j
for s in glob.glob(f"{RUNS}/*/*/summary.json"):
    j = json.load(open(s)); key = s.split("/runs/")[1].rsplit("/", 1)[0]
    j["log"] = [json.loads(l) for l in open(os.path.join(os.path.dirname(s), "log.jsonl"))]
    report["runs"][key] = j
for p in glob.glob(f"{RUNS}/*/*/pred_*.npy") + glob.glob(f"{RUNS}/*/*/*.pt"):
    report["pred_sizes_gb"][p.split("/runs/")[1]] = round(os.path.getsize(p) / 1e9, 3)
    os.remove(p)
json.dump(report, open(f"{OUT}/timing_report.json", "w"), indent=1)
for k, r in sorted(report["runs"].items()):
    print(k, "epoch_s:", [round(e["train_s"] + e["val_s"], 1) for e in r["log"]], "predict_s:", r["predict_s"],
          "gpu_mem_gb:", r["log"][-1]["gpu_mem_gb"])
print("total", round(TOTAL), "s")
