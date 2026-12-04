"""Run several training jobs at once, one per GPU, as separate processes.

Each job gets CUDA_VISIBLE_DEVICES=<gpu>, its own output folder and its own log file. Waits for all,
then writes <out_root>/<phase>_wall.json with wall time per job and for the whole phase.

Usage (from a notebook):
  python run_parallel.py --phase B --out-root /kaggle/working/runs \
     --job "0|gwnet_E1_s1|--model gwnet --split E1 --seed 1 --epochs 2" \
     --job "1|gwnet_E2_s0|--model gwnet --split E2 --seed 0 --epochs 2" \
     --common "--data /kaggle/input/... --amp"
Job format: "<gpu>|<run name>|<extra args for train_nn.py>".
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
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

    procs = []
    t0 = time.time()
    for spec in a.job:
        gpu, name, extra = spec.split("|", 2)
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1",
               "PYTHONDONTWRITEBYTECODE": "1"}
        cmd = [sys.executable, str(HERE / "train_nn.py"), "--out", str(out),
               *shlex.split(a.common), *shlex.split(extra)]
        log = open(out / "stdout.log", "w")
        print(f"[{a.phase}] start {name} on GPU {gpu}: {' '.join(cmd[2:])}", flush=True)
        procs.append((name, gpu, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT),
                      time.time(), log))

    res = {}
    for name, gpu, pr, ts, log in procs:
        rc = pr.wait()
        log.close()
        res[name] = {"gpu": gpu, "returncode": rc, "wall_s": round(time.time() - ts, 1)}
        tail = (root / name / "stdout.log").read_text().splitlines()[-4:]
        print(f"[{a.phase}] {name} rc={rc} wall={res[name]['wall_s']}s\n  " + "\n  ".join(tail), flush=True)
    summary = {"phase": a.phase, "n_parallel": len(procs), "phase_wall_s": round(time.time() - t0, 1), "jobs": res}
    (root / f"{a.phase}_wall.json").write_text(json.dumps(summary, indent=2))
    if any(r["returncode"] for r in res.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
