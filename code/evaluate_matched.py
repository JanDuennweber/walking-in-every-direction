#!/usr/bin/env python3
"""
Re-evaluates trained models with the same metrics as baselines.py
(legacy per-ground-truth metric of Table 4 and the one-to-one matched
precision/recall/F1), so that learned models and non-learning baselines
are scored identically. No retraining needed.

Usage (from code/):
    python3 evaluate_matched.py --data ../data/real_heldout_test.txt \
        --model isotropic:../results/row1/models/row1_real_only.pt \
        --model isotropic:../results/row2/models/....pt \
        --model isotropic:../results/row3/models/....pt \
        --model anisotropic:../results/row4/models/....pt
"""

import argparse
import csv
import os

import torch

from archs.anisotropic_pixel_embedding_net import AnisotropicPixelEmbeddingNet
from archs.isotropic_pixel_embedding_net import MyPixelEmbeddingNet
from baselines import THRESHOLDS, evaluate, load
from postprocess.postprocess_util import post_process_model_output

ARCHS = {"isotropic": MyPixelEmbeddingNet, "anisotropic": AnisotropicPixelEmbeddingNet}


def make_segmenter(model):
    def segment(x):
        inp = torch.from_numpy(x).float()[None, None]
        with torch.no_grad():
            out = model(inp)
        # same post-processing as evaluate.py: mean shift (bandwidth 2.5) on
        # activated cells; returns cluster id + 1 on activated cells, 0 elsewhere
        return post_process_model_output(out, inp)[0].astype(int)
    return segment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", action="append", required=True, help="arch:path.pt")
    ap.add_argument("--csv", help="also append the results to this CSV file")
    ap.add_argument("--label", default="", help="condition label for the CSV, e.g. row4")
    args = ap.parse_args()

    frames = load(args.data)
    rows = []
    print(f"== {args.data}: {len(frames)} frames")
    print(f"{'model':50s} {'IoU':>4s} {'legacy':>7s} {'prec':>6s} {'rec':>6s} {'F1':>6s}  #gt/#pred")
    for spec in args.model:
        arch, path = spec.split(":", 1)
        model = ARCHS[arch]()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        res, n_gt, n_pred = evaluate(frames, make_segmenter(model))
        for t in THRESHOLDS:
            r = res[t]
            print(f"{path[-50:]:50s} {t:4.2f} {r['legacy']:7.3f} {r['prec']:6.3f} {r['rec']:6.3f} "
                  f"{r['f1']:6.3f}  {n_gt}/{n_pred}")
            rows.append({"label": args.label, "model": path, "data": os.path.basename(args.data),
                         "iou_threshold": t, "legacy": r["legacy"], "precision": r["prec"],
                         "recall": r["rec"], "f1": r["f1"], "n_gt": n_gt, "n_pred": n_pred})

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
