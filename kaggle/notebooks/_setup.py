# %% [markdown]
# # traffic-uq on Kaggle
# Uses the private datasets `trafficuq-sd-data` (processed LargeST San Diego, CC BY-NC 4.0) and
# `trafficuq-code` (src/trafficuq at a recorded git commit). Credits: see CREDITS.md in the code dataset.

# %%
import glob, json, os, platform, shutil, subprocess, sys, tarfile, time

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"{name} not found under /kaggle/input"
    return hits[0]

DATA_IN = os.path.dirname(find("flow.npy"))
# copy once to local disk: first reads from /kaggle/input are slow (~4-5 min measured on CPU)
DATA = "/tmp/sd-data"
_t = time.time()
shutil.copytree(DATA_IN, DATA, dirs_exist_ok=True)
DATA_COPY_S = round(time.time() - _t, 1)
print("data copied to local disk in", DATA_COPY_S, "s")
CODE = "/tmp/trafficuq"
shutil.rmtree(CODE, ignore_errors=True)
os.makedirs(CODE)
# Kaggle unpacks the uploaded tarball into a folder; accept either form
tars = glob.glob("/kaggle/input/**/trafficuq_code.tar.gz", recursive=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(CODE)
else:
    src = os.path.dirname(find("trafficuq_code/GIT_COMMIT"))
    shutil.rmtree(CODE)
    shutil.copytree(src, CODE)
COMMIT = open(f"{CODE}/GIT_COMMIT").read().strip()
sys.path.insert(0, f"{CODE}/src")
OUT = "/kaggle/working"
os.environ["TRAFFICUQ_DATA"] = DATA

def sh(cmd):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print(r.stdout + r.stderr, flush=True)
    return r

def system_info():
    import psutil, torch
    info = {"code_commit": COMMIT, "data": DATA_IN, "data_copy_s": DATA_COPY_S, "python": platform.python_version(), "torch": torch.__version__,
            "cpu_count": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
            "disk_working_free_gb": round(shutil.disk_usage(OUT).free / 1e9, 1),
            "disk_tmp_free_gb": round(shutil.disk_usage("/tmp").free / 1e9, 1),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "gpu_mem_gb": [round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1)
                           for i in range(torch.cuda.device_count())]}
    return info

SYS = system_info()
print(json.dumps(SYS, indent=1))
json.dump(SYS, open(f"{OUT}/system_info.json", "w"), indent=1)
