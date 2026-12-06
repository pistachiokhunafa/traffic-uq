# %% [markdown]
# ## CPU session: baselines, conformal methods and scoring (no GPU quota)
# Commands are filled in from kaggle/sessions.json. Placeholders: {DATA}, {OUT}, {TMP}, and
# {CODE}, {PY} (python), {RUN:<name>} = folder of a run called <name> found under /kaggle/input (outputs of GPU sessions).

# %%
import re
SESSION = "{{SESSION}}"
COMMANDS = {{COMMANDS}}
TMP = "/tmp/work"
os.makedirs(TMP, exist_ok=True)

def _unflatten_reruns(dst="/tmp/reruns"):        # re-uploaded runs: dataset files "<run>__<file>" -> dst/<run>/<file>
    for p in glob.glob("/kaggle/input/**/trafficuq-reruns*/**/*__*", recursive=True):
        run, _, f = os.path.basename(p).partition("__")
        if not run or not f:
            continue
        os.makedirs(f"{dst}/{run}", exist_ok=True)
        if not os.path.exists(f"{dst}/{run}/{f}"):
            os.symlink(p, f"{dst}/{run}/{f}")
_unflatten_reruns()

def run_dir(name):
    hits = [os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{name}/config.json", recursive=True)
            + glob.glob(f"/tmp/reruns/{name}/config.json")]
    assert hits, f"run {name} not found under /kaggle/input"
    return hits[0]

log = []
T0 = time.time()
for c in COMMANDS:
    c = re.sub(r"\{RUN:([^}]+)\}", lambda m: run_dir(m.group(1)), c)
    c = c.replace("{DATA}", DATA).replace("{OUT}", OUT).replace("{TMP}", TMP)
    c = c.replace("{CODE}", CODE).replace("{PY}", sys.executable)
    t = time.time()
    full = f"cd {CODE} && PYTHONDONTWRITEBYTECODE=1 {sys.executable} -u {c}" if c.startswith("scripts/") else c
    step_log = f"{OUT}/step{len(log):02d}.log"
    print(f"$ {full}\n  (output -> {step_log})", flush=True)
    with open(step_log, "w") as fh:
        r = subprocess.run(full, shell=True, text=True, stdout=fh, stderr=subprocess.STDOUT)
    print("".join(open(step_log).readlines()[-15:]), flush=True)
    log.append({"cmd": c, "returncode": r.returncode, "seconds": round(time.time() - t, 1)})
    json.dump({"session": SESSION, "code_commit": COMMIT, "system": SYS, "steps": log,
               "session_s": round(time.time() - T0, 1)}, open(f"{OUT}/session_report.json", "w"), indent=1)
    assert r.returncode == 0, c
print(json.dumps(log, indent=1))
