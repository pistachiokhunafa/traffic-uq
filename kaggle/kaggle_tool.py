"""Mac-side helper: upload the private Kaggle datasets, build and push notebooks, fetch outputs.

  python kaggle_tool.py data            # create/version private dataset <user>/trafficuq-sd-data
  python kaggle_tool.py code            # create/version private dataset <user>/trafficuq-code (needs clean git tree)
  python kaggle_tool.py push NAME [--gpu]   # build notebooks/NAME.py -> kernels/NAME/, push (T4 x2 if --gpu)
  python kaggle_tool.py session S4      # session from sessions.json: GPU (gpu_session.py, T4 x2) or CPU ("cpu": true)
  python kaggle_tool.py status NAME
  python kaggle_tool.py fetch NAME      # download outputs to <ssd>/kaggle_outputs/NAME/<timestamp>/

Notebook sources are plain Python in notebooks/NAME.py with '# %%' cell separators; the shared setup
cell (notebooks/_setup.py) is prepended. Staging folders live on the SSD outside the repo.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent                                   # traffic-uq/
REPO = PROJ.parent                                   # start-the-up/
SSD = REPO.parent                                    # /Volumes/T7 Shield/traffic-uq
KAGGLE = str(SSD / ".venv" / "bin" / "kaggle")
USER = "vishalkumar5459"
DATA_SLUG = f"{USER}/trafficuq-sd-data"
CODE_SLUG = f"{USER}/trafficuq-code"
STAGE = SSD / "kaggle_staging"
OUTPUTS = SSD / "kaggle_outputs"
DATA_FILES = ["flow.npy", "n_obs.npy", "time.npy", "calendar.csv", "adj.npy", "meta.csv", "panel.npy",
              "build_info.json"]


def kaggle(*args: str, check: bool = True) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l)
    print(out)
    if check and r.returncode:
        sys.exit(r.returncode)
    return out


def exists(kind: str, slug: str) -> bool:
    r = subprocess.run([KAGGLE, kind, "status", slug], capture_output=True, text=True)
    return r.returncode == 0 and "404" not in r.stdout + r.stderr


def upload(stage: Path, slug: str, title: str, note: str, desc: str) -> None:
    meta = {"title": title, "id": slug, "licenses": [{"name": "other"}], "isPrivate": True,
            "description": desc}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    if exists("datasets", slug):
        kaggle("datasets", "version", "-p", str(stage), "-m", note, "-r", "skip")
    else:
        kaggle("datasets", "create", "-p", str(stage), "-r", "skip")


def cmd_data() -> None:
    src = PROJ / "data" / "processed" / "sd"
    st = STAGE / "sd-data"
    st.mkdir(parents=True, exist_ok=True)
    for f in DATA_FILES:
        if not (st / f).exists() or (st / f).stat().st_size != (src / f).stat().st_size:
            shutil.copy2(src / f, st / f)
    upload(st, DATA_SLUG, "trafficuq SD data",
           "processed San Diego 15-min data",
           "Private. LargeST San Diego (District 11) 15-min data 2017-2021, built by "
           "scripts/build_sd_dataset.py. Derived from LargeST (Liu et al., NeurIPS 2023 D&B), "
           "licensed CC BY-NC 4.0: non-commercial use only.")


def git(*a: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *a], text=True).strip()


def cmd_code() -> None:
    dirty = git("status", "--porcelain", "--", "traffic-uq/src", "traffic-uq/scripts", "traffic-uq/tests")
    if dirty:
        sys.exit(f"commit code first; uncommitted changes:\n{dirty}")
    commit = git("rev-parse", "HEAD")
    st = STAGE / "code"
    shutil.rmtree(st, ignore_errors=True)
    st.mkdir(parents=True)
    (st / "GIT_COMMIT").write_text(commit + "\n")
    with tarfile.open(st / "trafficuq_code.tar.gz", "w:gz") as tar:
        for part in ("src", "scripts", "tests", "CREDITS.md"):
            tar.add(PROJ / part, arcname=part,
                    filter=lambda ti: None if ("__pycache__" in ti.name or "/._" in ti.name
                                               or ti.name.split("/")[-1].startswith("._")) else ti)
        info = tarfile.TarInfo("GIT_COMMIT")
        data = (commit + "\n").encode()
        info.size = len(data)
        import io
        tar.addfile(info, io.BytesIO(data))
    upload(st, CODE_SLUG, "trafficuq code", f"code {commit[:10]}",
           f"Private. traffic-uq code (src/trafficuq, scripts, tests) at git commit {commit}.")
    print("code commit", commit)


def build_notebook(name: str, subst: dict | None = None) -> dict:
    cells = []
    body = HERE / "notebooks" / (f"{name}.py" if not subst else subst.pop("_TEMPLATE", "gpu_session.py"))
    for src in (HERE / "notebooks" / "_setup.py", body):
        text = src.read_text()
        for k, v in (subst or {}).items():
            text = text.replace("{{" + k + "}}", v)
        for chunk in text.split("# %%"):
            chunk = chunk.strip("\n")
            if chunk.strip():
                if chunk.lstrip().startswith("[markdown]"):
                    body = chunk.split("\n", 1)[1] if "\n" in chunk else ""
                    md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
                    cells.append({"cell_type": "markdown", "id": f"c{len(cells)}", "metadata": {}, "source": md})
                else:
                    cells.append({"cell_type": "code", "id": f"c{len(cells)}", "metadata": {}, "execution_count": None,
                                  "outputs": [], "source": chunk})
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                        "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def src_slug(s: str) -> str:
    """Session input -> kernel slug: 'S1' = GPU session trafficuq-gpu-s1; 'cpu-l1' = that kernel as named."""
    return f"{USER}/trafficuq-{s.lower()}" if "-" in s else f"{USER}/trafficuq-gpu-{s.lower()}"


def cmd_push(name: str, gpu: bool, subst: dict | None = None, kernel_sources: list | None = None,
             accelerator: str = "NvidiaTeslaT4", datasets: list | None = None) -> None:
    kd = HERE / "kernels" / name
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "notebook.ipynb").write_text(json.dumps(build_notebook(name, subst), indent=1))
    meta = {"id": f"{USER}/trafficuq-{name.replace('_', '-')}", "title": f"trafficuq {name.replace('_', ' ')}",
            "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [DATA_SLUG, CODE_SLUG] + [f"{USER}/{d}" for d in (datasets or [])],
            "competition_sources": [],
            "kernel_sources": kernel_sources or []}
    if gpu:
        meta["machine_shape"] = accelerator
    (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    args = ["kernels", "push", "-p", str(kd)]
    if gpu:
        args += ["--accelerator", accelerator]
    kaggle(*args)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(HERE / "push_log.tsv", "a") as f:
        f.write(f"{stamp}\t{name}\t{('T4x2' if accelerator == 'NvidiaTeslaT4' else accelerator) if gpu else 'CPU'}\t{git('rev-parse', 'HEAD')[:10]}\n")


def cmd_status(name: str) -> None:
    kaggle("kernels", "status", f"{USER}/trafficuq-{name.replace('_', '-')}", check=False)


def cmd_fetch(name: str) -> None:
    dest = OUTPUTS / name / time.strftime("%Y%m%d-%H%M%S")
    dest.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{USER}/trafficuq-{name.replace('_', '-')}", "-p", str(dest))
    print("saved to", dest)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "data":
        cmd_data()
    elif c == "code":
        cmd_code()
    elif c == "push":
        cmd_push(sys.argv[2], "--gpu" in sys.argv)
    elif c == "session":
        cfg = json.loads((HERE / "sessions.json").read_text())
        name = sys.argv[2]
        sess = cfg[name]
        if sess.get("cpu"):
            cmd_push(f"cpu_{name}", False, {"_TEMPLATE": "cpu_session.py", "SESSION": name,
                                            "COMMANDS": json.dumps(sess["commands"])},
                     kernel_sources=[src_slug(s) for s in sess.get("inputs", [])],
                     datasets=sess.get("datasets"))
        else:
            cmd_push(f"gpu_{name}", True, {"SESSION": name, "JOBS": json.dumps(sess["jobs"]),
                                           "COMMON": sess.get("common", cfg["_common"])},
                     kernel_sources=[src_slug(s) for s in sess.get("inputs", [])],
                     accelerator=sess.get("accelerator", "NvidiaTeslaT4"), datasets=sess.get("datasets"))
    elif c == "status":
        cmd_status(sys.argv[2])
    elif c == "fetch":
        cmd_fetch(sys.argv[2])
    else:
        sys.exit(__doc__)
