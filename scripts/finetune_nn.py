"""E3 repair strategy "monthly fine-tuning": continue training a trained neural run month by month.

Deployment simulation over the base run's test period. Each test origin is predicted by the model in use
in the month of its issue time. Before each month m whose previous month lies inside the test period
(47 fine-tunes for E1, 23 for E2), the current model is fine-tuned for --epochs-per-month epochs on the
origins whose 12 targets all lie in month m-1 and are known at the start of month m (o + 12 <= first step
of m). The model carries over from month to month (cumulative). Each month starts a fresh Adam at
lr = base lr x --lr-factor. The scaler stays the base run's (fixed normalisation, as in deployment).

The validation and calibration predictions are the base model's (copied), because that is the
information a deployed system has at the start of the test period. Output uses the common run format
(see trafficuq/runio.py), so score_conformal.py scores it like any other run.

Usage: python finetune_nn.py --base-run DIR --data DIR --out DIR [--epochs-per-month 5] [--lr-factor 0.1] [--amp]
Arguments shared with train_nn.py in a GPU session (--epochs, --patience, --pred-parts) are accepted and ignored.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from train_nn import Batcher  # noqa: E402
from trafficuq.data import IN_LEN, OUT_LEN, SPLITS, Scaler, load_sd, period_bounds, split_origins  # noqa: E402
from trafficuq.losses import QUANTILES, masked_pinball  # noqa: E402
from trafficuq.models.gwnet import QuantileGWNet, double_transition  # noqa: E402
from trafficuq.models.stid import QuantileSTID  # noqa: E402
from trafficuq.runio import code_version, open_pred, write_json  # noqa: E402


def build_model(cfg: dict, d, dev):
    if cfg["model"] == "gwnet":
        return QuantileGWNet(d.n_nodes, double_transition(d.adj), in_dim=3, horizon=OUT_LEN,
                             n_quantiles=len(QUANTILES), nhid=cfg["nhid"], dropout=cfg["dropout"]).to(dev)
    return QuantileSTID(d.n_nodes, input_len=IN_LEN, horizon=OUT_LEN, n_quantiles=len(QUANTILES),
                        dropout=cfg["dropout"]).to(dev)


def month_plan(time_index: pd.DatetimeIndex, test_orig: np.ndarray, test_start: str, T: int):
    """List of (month, origins to predict, fine-tune origins or None) in time order."""
    om = time_index[test_orig].to_period("M")
    plan = []
    for m in pd.unique(om):
        pred = test_orig[om == m]
        prev = m - 1
        ft = None
        if prev.start_time >= pd.Timestamp(test_start):
            s_prev = int(time_index.searchsorted(prev.start_time))
            s_m = int(time_index.searchsorted(m.start_time))
            cand = np.arange(max(s_prev - 1, IN_LEN - 1), s_m - OUT_LEN)       # targets o+1..o+12 in [s_prev, s_m)
            ft = cand[(cand + OUT_LEN < T) & (cand + 1 >= s_prev)]
        plan.append((str(m), pred, ft))
    return plan


def main() -> None:
    p = argparse.ArgumentParser(allow_abbrev=False)   # --epochs must not be read as --epochs-per-month
    p.add_argument("--base-run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs-per-month", type=int, default=5)
    p.add_argument("--lr-factor", type=float, default=0.1)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--save-horizons", default=None, help="default: the base run's")
    p.add_argument("--max-months", type=int, default=0, help="only the first N months (smoke tests)")
    p.add_argument("--max-train-batches", type=int, default=0, help="cap batches per fine-tune epoch (smoke tests)")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--origins-from-split", action="store_true",
                   help="take test origins from the split, not the base run (base runs with capped eval origins)")
    for ign in ("--epochs", "--patience", "--pred-parts", "--max-eval-origins", "--split", "--model"):
        p.add_argument(ign, default=None, help="accepted from GPU-session common args and ignored")
    a, ignored = p.parse_known_args()
    ignored += [f"{k}={v}" for k, v in vars(a).items() if k in ("epochs", "patience", "pred_parts", "max_eval_origins",
                                                               "split", "model") and v is not None]
    base = Path(a.base_run)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bcfg = json.loads((base / "config.json").read_text())
    seed = bcfg["seed"] if a.seed is None else a.seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    use_amp = a.amp and dev.type == "cuda"

    t0 = time.time()
    d = load_sd(a.data)
    split = SPLITS[bcfg["split"]]
    test_orig = (split_origins(d.time, split)["test"] if a.origins_from_split
                 else np.load(base / "origins_test.npy"))
    plan = month_plan(d.time, test_orig, split.test[0], len(d.time))
    if a.max_months:
        plan = plan[:a.max_months]
        test_orig = np.concatenate([x[1] for x in plan])
    scaler = Scaler(*bcfg["scaler"])
    batch = Batcher(d, scaler, dev)
    model = build_model(bcfg, d, dev)
    model.load_state_dict(torch.load(base / "best.pt", map_location=dev))
    hs = a.save_horizons or bcfg.get("save_horizons", "1,2,4,12")
    hsel = [int(h) - 1 for h in str(hs).split(",")]
    lr = bcfg["lr"] * a.lr_factor
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor() or dev.type

    for part in ("val", "calib"):                       # base model's predictions: what deployment starts with
        for f in (f"pred_{part}.npy", f"origins_{part}.npy"):
            if (base / f).exists():
                shutil.copyfile(base / f, out / f)
    np.save(out / "origins_test.npy", test_orig)
    arr = open_pred(out, "test", len(test_orig), len(hsel), d.n_nodes, len(QUANTILES))
    cfg = {"model": bcfg["model"], "split": bcfg["split"], "seed": seed, "strategy": "monthly_finetune",
           "base_run": str(base), "base_code_commit": bcfg.get("code_commit"), "code_commit": code_version(HERE),
           "epochs_per_month": a.epochs_per_month, "lr": lr, "lr_factor": a.lr_factor, "bs": a.bs, "amp": use_amp,
           "save_horizons": hs, "quantiles": QUANTILES, "scaler": bcfg["scaler"], "device_name": gpu,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "ignored_args": ignored,
           "nhid": bcfg.get("nhid"), "dropout": bcfg.get("dropout")}
    write_json(out / "config.json", cfg)
    tag = f"ft {bcfg['model']} {bcfg['split']} s{seed}"
    print(f"[{tag}] {gpu}, {len(plan)} months, {sum(x[2] is not None for x in plan)} fine-tunes, lr {lr:g}", flush=True)

    log = open(out / "log.jsonl", "w")
    pos, ft_total, pred_total = 0, 0.0, 0.0
    gscaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for month, pred_idx, ft_idx in plan:
        rec = {"month": month, "n_pred": int(len(pred_idx)), "n_ft": 0 if ft_idx is None else int(len(ft_idx))}
        tf = time.time()
        if ft_idx is not None and len(ft_idx):
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=bcfg.get("wd", 1e-4))
            model.train()
            losses = []
            for _ in range(a.epochs_per_month):
                perm = rng.permutation(ft_idx)
                nb = max(len(perm) // a.bs, 1)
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
                    if not torch.isfinite(loss):                       # month with no observed targets
                        continue
                    gscaler.scale(loss).backward()
                    gscaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                    gscaler.step(opt)
                    gscaler.update()
                    tot += loss.item()
                losses.append(round(tot / nb, 4))
            rec["ft_pinball_by_epoch"] = losses
        if dev.type == "cuda":
            torch.cuda.synchronize()
        rec["ft_s"] = round(time.time() - tf, 2)
        ft_total += rec["ft_s"]
        tp = time.time()
        model.eval()
        s = n = 0.0
        with torch.no_grad():
            for k in range(0, len(pred_idx), 256):
                ids = pred_idx[k:k + 256]
                x, y = batch(torch.as_tensor(ids, device=dev))
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    q = scaler.inverse(model(x).float())
                arr[pos:pos + len(ids)] = q[:, hsel].to(torch.float16).cpu().numpy()
                pos += len(ids)
                m = (~torch.isnan(y)).sum().item()
                if m:
                    s += masked_pinball(q, y).item() * m
                    n += m
        rec["test_pinball_month"] = round(s / max(n, 1), 4)                # uncalibrated, after this month's model
        rec["pred_s"] = round(time.time() - tp, 2)
        pred_total += rec["pred_s"]
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[{tag}] {month}: ft {rec['n_ft']} origins {rec['ft_s']}s, test pinball {rec['test_pinball_month']}",
              flush=True)
    arr.flush()
    del arr
    assert pos == len(test_orig)
    torch.save(model.state_dict(), out / "last.pt")
    write_json(out / "summary.json", {**cfg, "months": len(plan), "finetunes": sum(x[2] is not None for x in plan),
                                      "finetune_s": round(ft_total, 1), "predict_s": round(pred_total, 1),
                                      "total_s": round(time.time() - t0, 1)})
    print(f"[{tag}] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
