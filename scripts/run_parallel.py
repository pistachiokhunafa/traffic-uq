"""Run training jobs on several GPUs at once: one queue per GPU, separate processes.

Jobs for different GPUs run in parallel; jobs for the same GPU run one after another, in the order given.
Each job gets CUDA_VISIBLE_DEVICES=<gpu>, its own output folder and its own log file. Waits for all,
then writes <out_root>/<phase>_wall.json with wall time per job and for the whole phase.

Usage (from a notebook):
  python run_parallel.py --phase B --out-root /kaggle/working/runs \
     --job "0|gwnet_E1_s1|--model gwnet --split E1 --seed 1 --epochs 2" \
     --job "1|gwnet_E2_s0|--model gwnet --split E2 --seed 0 --epochs 2" \
     --common "--data /kaggle/input/... --amp"
Job format: "<gpu>|<run name>|<extra args for train_nn.py>"; a job with --base-run runs finetune_nn.py.
A letter after the GPU id ("0a", "0b") makes separate queues that share that GPU (single-GPU machines).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--job", action="append", required=True)
    p.add_argument("--common", default="")
    a = p.parse_args()
    root = Path(a.out_root)
    root.mkdir(parents=True, exist_ok=True)

    queues: dict[str, list[tuple[str, str]]] = {}
    for spec in a.job:
        gpu, name, extra = spec.split("|", 2)
        queues.setdefault(gpu, []).append((name, extra))

    res: dict[str, dict] = {}
    lock = threading.Lock()

    def run_queue(gpu: str, jobs: list[tuple[str, str]]) -> None:
        for name, extra in jobs:
            out = root / name
            out.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu.rstrip("abcdefgh"), "PYTHONUNBUFFERED": "1",
                   "PYTHONDONTWRITEBYTECODE": "1"}
            script = "finetune_nn.py" if "--base-run" in extra else "train_nn.py"   # E3 fine-tuning jobs
            cmd = [sys.executable, str(HERE / script), "--out", str(out),
                   *shlex.split(a.common), *shlex.split(extra)]
            with lock:
                print(f"[{a.phase}] start {name} on GPU {gpu}: {' '.join(cmd[2:])}", flush=True)
            ts = time.time()
            with open(out / "stdout.log", "w") as log:
                rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            tail = (out / "stdout.log").read_text().splitlines()[-4:]
            with lock:
                res[name] = {"gpu": gpu, "returncode": rc, "wall_s": round(time.time() - ts, 1),
                             "start_offset_s": round(ts - t0, 1)}
                print(f"[{a.phase}] {name} rc={rc} wall={res[name]['wall_s']}s\n  " + "\n  ".join(tail), flush=True)

    t0 = time.time()
    threads = [threading.Thread(target=run_queue, args=(g, j)) for g, j in queues.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary = {"phase": a.phase, "n_parallel": len(queues), "n_jobs": len(a.job), "phase_wall_s": round(time.time() - t0, 1), "jobs": res}
    (root / f"{a.phase}_wall.json").write_text(json.dumps(summary, indent=2))
    if any(r["returncode"] for r in res.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
