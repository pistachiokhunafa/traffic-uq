# %% [markdown]
# ## GPU session (T4 x2): two independent training queues, one per GPU
# Session name, jobs and settings are filled in from kaggle/sessions.json when the notebook is pushed.
# Each run writes to /kaggle/working/runs/<run>/ (config, log, best/last checkpoint, predictions, summary).

# %%
SESSION = "{{SESSION}}"
JOBS = {{JOBS}}          # "<gpu>|<run name>|<extra args>"; jobs on the same GPU run one after another
COMMON = f"--data {DATA} {{COMMON}}"

def _unflatten_reruns(dst="/tmp/reruns"):        # re-uploaded runs: dataset files "<run>__<file>" -> dst/<run>/<file>
    for p in glob.glob("/kaggle/input/**/trafficuq-reruns*/**/*__*", recursive=True):
        run, _, f = os.path.basename(p).partition("__")
        if not run or not f:
            continue
        os.makedirs(f"{dst}/{run}", exist_ok=True)
        if not os.path.exists(f"{dst}/{run}/{f}"):
            os.symlink(p, f"{dst}/{run}/{f}")
_unflatten_reruns()

def run_dir(name):                       # {RUN:<name>} = a run folder from an earlier session (kernel_sources)
    hits = [os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{name}/best.pt", recursive=True)
            + glob.glob(f"/tmp/reruns/{name}/best.pt")]
    assert hits, f"run {name} not found under /kaggle/input"
    return hits[0]

import re
JOBS = [re.sub(r"\{RUN:([^}]+)\}", lambda m: run_dir(m.group(1)), j) for j in JOBS]
sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv")
T0 = time.time()
args = " ".join(f'--job "{j}"' for j in JOBS)
r = sh(f'cd {CODE} && {sys.executable} scripts/run_parallel.py --phase {SESSION} --out-root {OUT}/runs '
       f'--common "{COMMON}" {args}')
TOTAL = round(time.time() - T0, 1)

# %%
report = {"session": SESSION, "code_commit": COMMIT, "system": SYS, "jobs": JOBS, "common": COMMON,
          "session_s": TOTAL, "returncode": r.returncode, "runs": {}, "files_gb": {}}
for s in glob.glob(f"{OUT}/runs/*/summary.json"):
    name = s.split("/")[-2]
    j = json.load(open(s))
    j["log"] = [json.loads(l) for l in open(os.path.join(os.path.dirname(s), "log.jsonl"))]
    report["runs"][name] = j
for p in glob.glob(f"{OUT}/runs/*/*"):
    report["files_gb"][p.split("/runs/")[1]] = round(os.path.getsize(p) / 1e9, 3)
json.dump(report, open(f"{OUT}/session_report.json", "w"), indent=1)
for k, v in sorted(report["runs"].items()):            # fine-tune runs have other summary keys
    print(k, {f: v.get(f) for f in ("epochs_run", "best_epoch", "stopped", "train_s", "best_val_pinball",
                                    "finetunes", "finetune_s", "total_s") if v.get(f) is not None})
print("session", round(TOTAL / 3600, 2), "h; output", round(sum(report["files_gb"].values()), 1), "GB")
assert r.returncode == 0
