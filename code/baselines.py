#!/usr/bin/env python3
"""
Non-learning baselines for footstep instance segmentation (JAISE revision,
AE comment 3).

Baseline 1: connected components on the sensor topology. Each triangle of
            the 20x40 map is a node; two activated triangles are connected
            if they share an edge ("edge") or at least a corner ("vertex").
            For comparison, 4-/8-connectivity on the raw 20x40 array is also
            reported ("grid4", "grid8").
Baseline 2: clustering of the centroids of activated triangles in floor
            coordinates (unit = side of one square = half a module edge):
            mean shift (bandwidth) and DBSCAN with min_samples=1 (eps).
            The free parameter is chosen on the synthetic validation set,
            never on real recordings.

Triangle geometry: identical to visualizeInstanceSegOutputWithTriangles in
postprocess/postprocess_util.py (20x20 squares, each split into two
triangles, diagonal alternating with (i+j) % 2; column 2j+k of the map is
triangle k of square j).

Metrics, both at IoU thresholds 0.5 / 0.75 / 0.95:
  legacy  -- exactly as calculate_metrics_for_batch (per ground-truth best
             IoU, precision == recall, averaged over frames), so that the
             numbers are comparable with Table 4 of the submitted paper.
  matched -- one-to-one (Hungarian) matching on IoU; TP = matched pairs with
             IoU > threshold; precision = TP / #predicted instances,
             recall = TP / #ground-truth instances, pooled over all frames.

Usage:
    python3 baselines.py --tune data/val_synthetic.txt \
        --eval data/real_heldout_test.txt data/real_scarce.txt
"""

import argparse
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import label as nd_label
from sklearn.cluster import DBSCAN, MeanShift

H, W = 20, 40
THRESHOLDS = [0.50, 0.75, 0.95]


# ---------------------------------------------------------------- data
def load(path):
    frames = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            inp, masks = line.split(":")
            x = np.array([int(c) for c in inp[: H * W]], dtype=np.uint8).reshape(H, W)
            gts = [np.array([int(c) for c in m], dtype=np.uint8).reshape(H, W)
                   for m in masks.split(",") if m]
            frames.append((x, gts))
    return frames


# ------------------------------------------------------------ geometry
def triangle_vertices():
    """vertices[r, c] = three (x, y) corners of the triangle at map cell (r, c)."""
    V = np.zeros((H, W, 3, 2))
    for i in range(H):
        for j in range(W // 2):
            p0, p1, p2, p3 = (j, i), (j, i + 1), (j + 1, i), (j + 1, i + 1)
            if (i + j) % 2 != 0:
                V[i, 2 * j + 0] = [p0, p1, p2]
                V[i, 2 * j + 1] = [p1, p3, p2]
            else:
                V[i, 2 * j + 1] = [p0, p3, p2]
                V[i, 2 * j + 0] = [p0, p1, p3]
    return V


VERTS = triangle_vertices()
CENTROIDS = VERTS.mean(axis=2)  # H x W x 2
_KEYS = [[{tuple(v) for v in VERTS[r, c]} for c in range(W)] for r in range(H)]


def _adjacent(a, b, shared):
    return len(_KEYS[a[0]][a[1]] & _KEYS[b[0]][b[1]]) >= shared


# ------------------------------------------------------------ baselines
def cc_triangles(x, shared):
    """shared=2: edge adjacency, shared=1: vertex adjacency."""
    cells = list(zip(*np.nonzero(x)))
    parent = list(range(len(cells)))

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a in range(len(cells)):
        for b in range(a + 1, len(cells)):
            if abs(cells[a][0] - cells[b][0]) <= 1 and abs(cells[a][1] - cells[b][1]) <= 3 \
                    and _adjacent(cells[a], cells[b], shared):
                parent[find(a)] = find(b)
    out = np.zeros((H, W), dtype=int)
    roots = {}
    for k, (r, c) in enumerate(cells):
        out[r, c] = roots.setdefault(find(k), len(roots) + 1)
    return out


def cc_grid(x, conn):
    structure = np.ones((3, 3)) if conn == 8 else None
    out, _ = nd_label(x, structure=structure)
    return out


def cluster_centroids(x, method, param):
    cells = np.argwhere(x > 0)
    out = np.zeros((H, W), dtype=int)
    if len(cells) == 0:
        return out
    pts = CENTROIDS[cells[:, 0], cells[:, 1]]
    if method == "meanshift":
        labels = MeanShift(bandwidth=param).fit(pts).labels_
    else:
        labels = DBSCAN(eps=param, min_samples=1).fit(pts).labels_
    out[cells[:, 0], cells[:, 1]] = labels + 1
    return out


# -------------------------------------------------------------- metrics
def iou_matrix(pred, gts):
    ids = [k for k in np.unique(pred) if k != 0]
    M = np.zeros((len(gts), len(ids)))
    for g, gt in enumerate(gts):
        gb = gt > 0
        for p, k in enumerate(ids):
            pb = pred == k
            union = np.logical_or(gb, pb).sum()
            M[g, p] = np.logical_and(gb, pb).sum() / union if union else 0.0
    return M


def evaluate(frames, segment):
    legacy = {t: [] for t in THRESHOLDS}
    tp = {t: 0 for t in THRESHOLDS}
    n_pred = n_gt = 0
    for x, gts in frames:
        pred = segment(x)
        M = iou_matrix(pred, gts)
        n_gt += M.shape[0]
        n_pred += M.shape[1]
        best = M.max(axis=1) if M.shape[1] else np.zeros(M.shape[0])
        rows, cols = linear_sum_assignment(-M) if M.size else ([], [])
        for t in THRESHOLDS:
            if M.shape[0]:
                legacy[t].append(float((best > t).mean()))
            tp[t] += int(sum(M[r, c] > t for r, c in zip(rows, cols)))
    res = {}
    for t in THRESHOLDS:
        p = tp[t] / n_pred if n_pred else 0.0
        r = tp[t] / n_gt if n_gt else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        res[t] = dict(legacy=float(np.mean(legacy[t])), prec=p, rec=r, f1=f1)
    return res, n_gt, n_pred


# ------------------------------------------------------------------ main
def tune(frames, method, grid):
    best = None
    for v in grid:
        res, _, _ = evaluate(frames, lambda x: cluster_centroids(x, method, v))
        f1 = res[0.5]["f1"]
        print(f"  tune {method} param={v:.2f}: F1@0.5={f1:.4f}", file=sys.stderr)
        if best is None or f1 > best[1]:
            best = (v, f1)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", required=True, help="synthetic validation file")
    ap.add_argument("--eval", nargs="+", required=True)
    args = ap.parse_args()

    val = load(args.tune)
    bw = tune(val, "meanshift", np.arange(0.5, 4.01, 0.25))
    eps = tune(val, "dbscan", np.arange(0.5, 3.01, 0.1))

    methods = {
        "CC triangle edge": lambda x: cc_triangles(x, 2),
        "CC triangle vertex": lambda x: cc_triangles(x, 1),
        "CC grid 4-conn": lambda x: cc_grid(x, 4),
        "CC grid 8-conn": lambda x: cc_grid(x, 8),
        f"MeanShift bw={bw:.2f}": lambda x: cluster_centroids(x, "meanshift", bw),
        f"DBSCAN eps={eps:.2f}": lambda x: cluster_centroids(x, "dbscan", eps),
    }
    for path in [args.tune] + args.eval:
        frames = load(path)
        print(f"\n== {path}: {len(frames)} frames")
        print(f"{'method':24s} {'IoU':>4s} {'legacy':>7s} {'prec':>6s} {'rec':>6s} {'F1':>6s}  #gt/#pred")
        for name, seg in methods.items():
            res, n_gt, n_pred = evaluate(frames, seg)
            for t in THRESHOLDS:
                r = res[t]
                print(f"{name:24s} {t:4.2f} {r['legacy']:7.3f} {r['prec']:6.3f} {r['rec']:6.3f} "
                      f"{r['f1']:6.3f}  {n_gt}/{n_pred}")


if __name__ == "__main__":
    main()
