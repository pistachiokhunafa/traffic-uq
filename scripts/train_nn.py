"""Train a 7-quantile neural forecaster (Graph WaveNet or STID) on LargeST San Diego, one split and seed.

Runs on one GPU (pick it with CUDA_VISIBLE_DEVICES), or CPU/MPS for smoke tests. All data sits on the
device; batches are gathered by index (no DataLoader). Inputs = scaled flow, time-of-day, day-of-week
(--inputs recent), plus yesterday/last week +-30 min and holiday flags with --inputs seasonal (see Batcher).
GWNet follows LargeST's SD setting (batch 64, lr 1e-3, wd 1e-4, dropout 0.3, clip 5, doubletransition +
adaptive adjacency). STID follows the paper (3 residual MLP layers, 32-d embeddings, dropout 0.15,
lr 2e-3, wd 1e-4). Loss: masked pinball over 7 quantiles. The code version (git commit) is recorded.

Writes to --out:
  config.json, log.jsonl (one line per epoch), best.pt, last.pt,
  pred_<part>.npy  float16 (n_origins, len(save_horizons), N, Q) in vehicles per 5 min
  origins_<part>.npy  int64 forecast-origin indices into the dataset
  summary.json     timings, best epoch, quick metrics (uncalibrated) per part

Usage: python train_nn.py --model gwnet|stid --data DIR --split E1 --seed 0 --out DIR [--epochs 100] [--amp]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from trafficuq.data import IN_LEN, OUT_LEN, SPLITS, Scaler, holiday_flags, load_sd, period_bounds, split_origins  # noqa: E402
from trafficuq.losses import QUANTILES, masked_pinball  # noqa: E402
from trafficuq.models.gwnet import QuantileGWNet, double_transition  # noqa: E402
from trafficuq.models.stid import QuantileSTID  # noqa: E402

DEFAULTS = {"gwnet": {"lr": 1e-3, "dropout": 0.3}, "stid": {"lr": 2e-3, "dropout": 0.15}}


def code_version() -> str:
    """Git commit of the code: GIT_COMMIT file (Kaggle code dataset) or git itself."""
    f = HERE.parent / "GIT_COMMIT"
    if f.exists():
        return f.read_text().strip()
    try:
        import subprocess
        return subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gwnet", choices=list(DEFAULTS))
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="E1", choices=list(SPLITS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="default per model")
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=None, help="default per model")
    p.add_argument("--nhid", type=int, default=32)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--amp", action="store_true", help="fp16 autocast on CUDA")
    p.add_argument("--max-train-minutes", type=float, default=1e9, help="stop training after this wall time")
    p.add_argument("--max-train-batches", type=int, default=0, help="cap batches per epoch (smoke tests)")
    p.add_argument("--max-eval-origins", type=int, default=0, help="cap val/pred origins (smoke tests)")
    p.add_argument("--pred-parts", default="val,calib,test")
    p.add_argument("--save-horizons", default="1,2,4,12", help="1-based horizons to save")
    p.add_argument("--device", default="auto")
    p.add_argument("--predict-only", default=None,
                   help="run folder with best.pt of an identical earlier run: skip training, only predict")
    p.add_argument("--inputs", default="recent", choices=["recent", "seasonal"],
                   help="recent: last 3 h (original models); seasonal: + yesterday/last week +-30 min, holidays")
    return p.parse_args()


SEAS_J = (-2, -1, 0, 1, 2)          # +-30 min around each forecast step, in 15-min steps
DAY, WEEK = 96, 672
N_SEASONAL_CH = 19
SEASONAL_CHANNELS = (["flow", "tod", "dow"] + [f"yday_{j:+d}" for j in SEAS_J] + [f"week_{j:+d}" for j in SEAS_J]
                     + ["miss_flow", "miss_yday", "miss_week", "hol_target", "hol_yday", "hol_week"])


class Batcher:
    """Builds model inputs and targets (B, 12, N) on the device from origin indices.

    inputs="recent" (original): (B, 3, N, 12) = scaled flow at t-11..t, time of day, day of week.
    inputs="seasonal": (B, 19, N, 12); slot k = 1..12 is aligned with forecast step t+k (channels 0-2 as above,
    on the input steps t-12+k):
      3-7    yesterday at t+k-96+j, j = -2..+2 (+-30 min)     8-12  last week at t+k-672+j, j = -2..+2
      13-15  missing flags: recent flow, yesterday (j=0), last week (j=0)
      16-18  holiday flags of the day of t+k, of t+k-96 and of t+k-672 (US federal holidays plus the day
             after Thanksgiving, Christmas Eve and New Year's Eve: data.holiday_days)
    Latest value used: t+12-96+2 = t-82 (no look-ahead). Flow before the data start counts as missing;
    holiday flags follow the calendar there too.
    """

    def __init__(self, d, scaler: Scaler, device, inputs: str = "recent"):
        flow = torch.from_numpy(np.asarray(d.flow, dtype=np.float32)).to(device)
        self.target = flow                                                     # NaN = missing
        z = (flow - scaler.mean) / scaler.std
        self.miss = torch.isnan(z).to(torch.float32)
        self.z = torch.nan_to_num(z, nan=0.0)                                  # missing input -> mean
        self.tod = torch.as_tensor(d.cal["tod"].values / 96.0, dtype=torch.float32, device=device)
        self.dow = torch.as_tensor(d.cal["dow"].values / 7.0, dtype=torch.float32, device=device)
        # holiday flags by calendar date, also for days before the data start (padded by one week + 30 min)
        self.hol_pad = WEEK + max(SEAS_J)
        t_ext = pd.date_range(d.time[0] - pd.Timedelta(minutes=15 * self.hol_pad), periods=len(d.time) + self.hol_pad,
                              freq="15min")
        self.hol = torch.as_tensor(holiday_flags(t_ext), device=device)        # federal + 3 extra days
        self.xoff = torch.arange(-IN_LEN + 1, 1, device=device)
        self.yoff = torch.arange(1, OUT_LEN + 1, device=device)
        self.n = flow.shape[1]
        self.inputs = inputs

    def _past(self, ti: torch.Tensor):
        """(B, 12) time indices -> scaled flow (B, N, 12) and missing flag; indices < 0 are missing."""
        ok = ti >= 0
        tc = ti.clamp_min(0)
        f = (self.z[tc] * ok[..., None]).permute(0, 2, 1)
        m = torch.where(ok[..., None], self.miss[tc], torch.ones_like(self.miss[tc])).permute(0, 2, 1)
        return f, m

    def __call__(self, idx: torch.Tensor):
        xi = idx[:, None] + self.xoff                                           # (B, 12)
        b = len(idx)
        f = self.z[xi].permute(0, 2, 1)                                         # (B, N, 12)
        tod = self.tod[xi][:, None, :].expand(b, self.n, IN_LEN)
        dow = self.dow[xi][:, None, :].expand(b, self.n, IN_LEN)
        y = self.target[idx[:, None] + self.yoff]                               # (B, 12, N)
        if self.inputs == "recent":
            return torch.stack([f, tod, dow], dim=1), y                         # (B, 3, N, 12)
        ti = idx[:, None] + self.yoff                                           # forecast steps t+1..t+12
        chans = [f, tod, dow]
        miss = {}
        for lag, name in ((DAY, "yday"), (WEEK, "week")):
            for j in SEAS_J:
                v, m = self._past(ti - lag + j)
                chans.append(v)
                if j == 0:
                    miss[name] = m
        chans += [self.miss[xi].permute(0, 2, 1), miss["yday"], miss["week"]]
        for lag in (0, DAY, WEEK):
            tl = ti - lag
            h = self.hol[tl + self.hol_pad]
            chans.append(h[:, None, :].expand(b, self.n, OUT_LEN))
        x = torch.stack(chans, dim=1)
        assert x.shape[1] == N_SEASONAL_CH
        return x, y


def build_model(name: str, d, inputs: str, nhid: int, dropout: float):
    in_dim = N_SEASONAL_CH if inputs == "seasonal" else 3
    if name == "gwnet":
        return QuantileGWNet(d.n_nodes, double_transition(d.adj), in_dim=in_dim, horizon=OUT_LEN,
                             n_quantiles=len(QUANTILES), nhid=nhid, dropout=dropout)
    return QuantileSTID(d.n_nodes, input_len=IN_LEN, horizon=OUT_LEN, n_quantiles=len(QUANTILES),
                        dropout=dropout, extra_channels=in_dim - 3)


def main() -> None:
    a = parse()
    for k, v in DEFAULTS[a.model].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else
                           "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = torch.device(a.device)
    use_amp = a.amp and dev.type == "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    t0 = time.time()
    d = load_sd(a.data)
    split = SPLITS[a.split]
    orig = split_origins(d.time, split)
    if a.max_eval_origins:
        orig = {k: (v if k == "train" else v[:a.max_eval_origins]) for k, v in orig.items()}
    scaler = Scaler.fit(d.flow, *period_bounds(d.time, *split.train))
    batch = Batcher(d, scaler, dev, a.inputs)
    model = build_model(a.model, d, a.inputs, a.nhid, a.dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    gscaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_params = sum(p.numel() for p in model.parameters())
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor() or dev.type
    cfg = {**vars(a), "code_commit": code_version(), "device_name": gpu, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "n_params": n_params, "quantiles": QUANTILES, "scaler": [scaler.mean, scaler.std],
           "n_origins": {k: int(len(v)) for k, v in orig.items()}, "torch": torch.__version__}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    tag = f"{a.model}{'+seas' if a.inputs == 'seasonal' else ''} {a.split} s{a.seed}"
    print(f"[{tag}] {gpu}, params {n_params:,}, train origins {len(orig['train']):,}", flush=True)
    setup_s = time.time() - t0

    def predict(idx_np: np.ndarray, bs: int = 256):
        model.eval()
        with torch.no_grad():
            for k in range(0, len(idx_np), bs):
                idx = torch.as_tensor(idx_np[k:k + bs], device=dev)
                x, y = batch(idx)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    q = model(x)
                yield idx_np[k:k + bs], scaler.inverse(q.float()), y

    def val_loss(idx_np: np.ndarray) -> float:
        s = n = 0.0
        for _, q, y in predict(idx_np):
            m = (~torch.isnan(y)).sum().item()
            s += masked_pinball(q, y).item() * m
            n += m
        return s / max(n, 1)

    log = open(out / "log.jsonl", "a")
    best, best_ep, bad = float("inf"), -1, 0
    if a.predict_only:                                   # reuse trained weights (e.g. after an output-disk failure)
        import shutil
        shutil.copyfile(Path(a.predict_only) / "best.pt", out / "best.pt")
        a.epochs = 0
        print(f"[{tag}] predict-only from {a.predict_only}", flush=True)
    train_t0 = time.time()
    epoch_times = []
    stopped = "max_epochs"
    for ep in range(1, a.epochs + 1):
        model.train()
        te = time.time()
        perm = rng.permutation(orig["train"])
        nb = len(perm) // a.bs
        if a.max_train_batches:
            nb = min(nb, a.max_train_batches)
        tot = 0.0
        for k in range(nb):
            idx = torch.as_tensor(perm[k * a.bs:(k + 1) * a.bs], device=dev)
            x, y = batch(idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                q = model(x)
            loss = masked_pinball(scaler.inverse(q.float()), y)
            gscaler.scale(loss).backward()
            gscaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            gscaler.step(opt)
            gscaler.update()
            tot += loss.item()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        train_s = time.time() - te
        tv = time.time()
        vl = val_loss(orig["val"])
        val_s = time.time() - tv
        epoch_times.append(train_s + val_s)
        rec = {"epoch": ep, "train_pinball": tot / max(nb, 1), "val_pinball": vl, "train_s": round(train_s, 2),
               "val_s": round(val_s, 2), "batches": nb,
               "gpu_mem_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 2) if dev.type == "cuda" else None,
               "wall_min": round((time.time() - t0) / 60, 2)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[{tag}] ep {ep} train {rec['train_pinball']:.3f} val {vl:.3f} "
              f"({train_s:.1f}+{val_s:.1f}s)", flush=True)
        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best}
        if vl < best:
            best, best_ep, bad = vl, ep, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
        torch.save(ckpt, out / "last.pt")
        if bad >= a.patience:
            stopped = "early_stopping"
            break
        if (time.time() - train_t0) / 60 > a.max_train_minutes:
            stopped = "time_limit"
            break
    train_total = time.time() - train_t0

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    hsel = [int(h) - 1 for h in a.save_horizons.split(",")]
    qmid = len(QUANTILES) // 2
    i05, i95, i10, i90 = (QUANTILES.index(v) for v in (0.05, 0.95, 0.1, 0.9))
    quick, pred_s = {}, {}
    for part in [p for p in a.pred_parts.split(",") if p]:
        tp = time.time()
        idx_all = orig[part]
        arr = np.lib.format.open_memmap(out / f"pred_{part}.npy", mode="w+", dtype=np.float16,
                                        shape=(len(idx_all), len(hsel), d.n_nodes, len(QUANTILES)))
        np.save(out / f"origins_{part}.npy", idx_all)
        acc = {k: torch.zeros(OUT_LEN, device=dev, dtype=torch.float64) for k in ("n", "ae", "pin", "c80", "c90")}
        pos = 0
        for ids, q, y in predict(idx_all):
            arr[pos:pos + len(ids)] = q[:, hsel].to(torch.float16).cpu().numpy()
            pos += len(ids)
            m = ~torch.isnan(y)
            yz = torch.where(m, y, torch.zeros_like(y))
            acc["n"] += m.sum((0, 2))
            acc["ae"] += ((q[..., qmid] - yz).abs() * m).sum((0, 2))
            for qi, lvl in enumerate(QUANTILES):
                dlt = yz - q[..., qi]
                acc["pin"] += (torch.maximum(lvl * dlt, (lvl - 1) * dlt) * m).sum((0, 2)) / len(QUANTILES)
            acc["c80"] += (((yz >= q[..., i10]) & (yz <= q[..., i90])) & m).sum((0, 2))
            acc["c90"] += (((yz >= q[..., i05]) & (yz <= q[..., i95])) & m).sum((0, 2))
        arr.flush()
        del arr
        n = acc["n"].clamp_min(1)
        quick[part] = {k: (acc[k] / n).cpu().numpy().round(4).tolist() for k in ("ae", "pin", "c80", "c90")}
        quick[part]["note"] = "per horizon 1..12; ae = MAE of median; pin = mean pinball (~CRPS/2-scale); uncalibrated"
        pred_s[part] = round(time.time() - tp, 1)
        print(f"[{tag}] {part}: MAE h1/h4/h12 "
              f"{quick[part]['ae'][0]:.2f}/{quick[part]['ae'][3]:.2f}/{quick[part]['ae'][11]:.2f}, "
              f"cov90 h4 {quick[part]['c90'][3]:.3f} ({pred_s[part]}s)", flush=True)

    summary = {"model": a.model, "split": a.split, "seed": a.seed, "code_commit": cfg["code_commit"],
               "device_name": gpu,
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "epochs_run": len(epoch_times), "best_epoch": best_ep, "best_val_pinball": best, "stopped": stopped,
               "setup_s": round(setup_s, 1), "train_s": round(train_total, 1),
               "epoch_s_mean": round(float(np.mean(epoch_times)), 2) if epoch_times else None,
               "epoch_s_first": round(epoch_times[0], 2) if epoch_times else None,
               "epoch_s_rest_mean": round(float(np.mean(epoch_times[1:])), 2) if len(epoch_times) > 1 else None,
               "predict_s": pred_s, "total_s": round(time.time() - t0, 1), "quick_metrics": quick}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{tag}] done in {summary['total_s']}s", flush=True)


if __name__ == "__main__":
    main()
