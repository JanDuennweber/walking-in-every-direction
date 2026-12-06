#!/usr/bin/env python3
"""
Trains and evaluates walking-direction estimators (see direction.py).

Every data directory is split by scene: the first 85 % are for training,
the last 15 % for testing. A model is trained on the training scenes of one
condition and tested on the test scenes of every condition given with
--test, so that e.g. a model trained on the narrow-range sampler is also
judged on uniformly distributed directions.

Output (--out): metrics/<model>.csv (one row per test condition) and
per_direction/<model>.csv (mean absolute error per 10-degree bin of the
true direction); summarize_direction.py combines them.

Usage:
    # conventional baseline (no training)
    python3 train_direction.py --method baseline --test ../data/direction/* --out ../results_direction
    # network trained on one condition
    python3 train_direction.py --method network --arch isotropic \\
        --train ../data/direction/robinson_hilbert --test ../data/direction/* \\
        --epochs 30 --seed 1 --out ../results_direction
"""

import argparse
import csv
import os
import random
import time

import numpy as np
import torch

from direction import (DirectionNet, angle_diff, baseline_direction, load_scenes, network_input,
                       queries, split_scenes, target_to_yaw, yaw_to_target)

BINS = 36


def metrics(pred, true):
    """pred may contain NaN (no estimate); those count as 90 degrees error,
    the expected error of a random guess, and lower the coverage."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    covered = ~np.isnan(pred)
    err = np.full(len(true), 90.0)
    err[covered] = np.abs(angle_diff(pred[covered], true[covered]))
    bins = (true // (360 / BINS)).astype(int) % BINS
    per_bin = [float(err[bins == b].mean()) if np.any(bins == b) else float("nan") for b in range(BINS)]
    return {
        "n": len(true),
        "coverage": float(covered.mean()),
        "mae": float(err.mean()),
        "median_ae": float(np.median(err)),
        "within_15": float((err <= 15).mean()),
        "within_30": float((err <= 30).mean()),
        "worst_bin_mae": float(np.nanmax(per_bin)),
    }, per_bin


def write_rows(out, model_name, rows, per_bin_rows):
    """One file per model (parallel runs never write the same file):
    <out>/metrics/<model>.csv and <out>/per_direction/<model>.csv."""
    for sub, rs in (("metrics", rows), ("per_direction", per_bin_rows)):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        with open(os.path.join(out, sub, model_name + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)


def as_tensor(qs):
    return np.stack([network_input(q) for q in qs]).astype(np.uint8)


def predict(model, x, device, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).float().to(device)
            out.append(model(xb).cpu().numpy())
    return target_to_yaw(np.concatenate(out)) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["baseline", "network"], required=True)
    ap.add_argument("--arch", choices=["isotropic", "oriented"], default="isotropic")
    ap.add_argument("--train", help="data directory of the training condition (network only)")
    ap.add_argument("--test", nargs="+", required=True, help="data directories to test on")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cond = lambda d: os.path.basename(os.path.normpath(d))

    model, name = None, "baseline"
    if args.method == "network":
        assert args.train, "--train is required for --method network"
        train_scenes, _ = split_scenes(load_scenes(args.train))
        tq = queries(train_scenes)
        x = as_tensor(tq)
        y = yaw_to_target(np.array([q.inst.yaw for q in tq]))
        print(f"train {cond(args.train)}: {len(train_scenes)} scenes, {len(tq)} queries")
        model = DirectionNet(oriented=args.arch == "oriented").to(device)
        print("parameters:", sum(p.numel() for p in model.parameters()))
        opt = torch.optim.Adam(model.parameters())
        gen = torch.Generator().manual_seed(args.seed)
        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(x), generator=gen).numpy()
            total, t0 = 0.0, time.time()
            for i in range(0, len(perm) - args.batch_size + 1, args.batch_size):
                idx = perm[i:i + args.batch_size]
                xb = torch.from_numpy(x[idx]).float().to(device)
                yb = torch.from_numpy(y[idx]).to(device)
                loss = (1.0 - (model(xb) * yb).sum(dim=1)).mean()   # 1 - cos(error)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            print(f"epoch {epoch}: loss {total / len(perm):.4f} ({time.time() - t0:.0f} s)", flush=True)
        name = f"network_{args.arch}_{cond(args.train)}_seed{args.seed}"
        os.makedirs(args.out, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(args.out, name + ".pt"))

    rows, per_bin_rows = [], []
    for d in args.test:
        _, test_scenes = split_scenes(load_scenes(d))
        qs = queries(test_scenes)
        true = np.array([q.inst.yaw for q in qs])
        if model is None:
            pred = np.array([np.nan if (p := baseline_direction(q)) is None else p for q in qs])
        else:
            pred = predict(model, as_tensor(qs), device)
        m, per_bin = metrics(pred, true)
        row = {"model": name, "method": args.method, "arch": args.arch if model else "",
               "train": cond(args.train) if model else "", "seed": args.seed if model else "",
               "test": cond(d), **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}}
        rows.append(row)
        per_bin_rows.append({"model": name, "test": cond(d),
                             **{f"bin{b * 10:03d}": round(v, 2) for b, v in enumerate(per_bin)}})
        print(f"{name} on {cond(d)}: " + ", ".join(f"{k}={row[k]}" for k in
              ["n", "coverage", "mae", "median_ae", "within_15", "within_30", "worst_bin_mae"]))
    write_rows(args.out, name, rows, per_bin_rows)


if __name__ == "__main__":
    main()
