#!/usr/bin/env python3
"""Combines results_direction/metrics/*.csv into summary.txt / summary.csv:
mean +- sd over seeds per (method, architecture, training condition, test
condition), and the per-direction errors (per_direction/*.csv) averaged over
seeds into per_direction_mean.csv (for plotting error over true direction).

Usage: python3 summarize_direction.py ../results_direction
"""
import csv
import glob
import os
import statistics
import sys

METRICS = ["coverage", "mae", "median_ae", "within_15", "within_30", "worst_bin_mae"]


def main():
    out = sys.argv[1]
    groups = {}
    for f in glob.glob(os.path.join(out, "metrics", "*.csv")):
        for r in csv.DictReader(open(f)):
            key = (r["method"], r["arch"], r["train"], r["test"])
            groups.setdefault(key, []).append(r)
    rows, lines = [], []
    lines.append(f"{'method':8s} {'arch':10s} {'train':18s} {'test':18s} {'n':>2s} "
                 + " ".join(f"{m:>15s}" for m in METRICS))
    for key in sorted(groups):
        rs = groups[key]
        row = dict(zip(["method", "arch", "train", "test"], key), n_runs=len(rs))
        cells = []
        for m in METRICS:
            v = [float(r[m]) for r in rs]
            mu, sd = statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0
            row[f"mean_{m}"], row[f"sd_{m}"] = round(mu, 4), round(sd, 4)
            cells.append(f"{mu:7.3f}+-{sd:6.3f}")
        rows.append(row)
        lines.append(f"{key[0]:8s} {key[1]:10s} {key[2]:18s} {key[3]:18s} {len(rs):2d} " + " ".join(cells))
    text = "\n".join(lines) + "\n"
    open(os.path.join(out, "summary.txt"), "w").write(text)
    if rows:
        with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # per-direction error averaged over seeds
    per = {}
    for f in glob.glob(os.path.join(out, "per_direction", "*.csv")):
        model = os.path.basename(f)[:-4]
        base = model.rsplit("_seed", 1)[0]
        for r in csv.DictReader(open(f)):
            per.setdefault((base, r["test"]), []).append(
                [float(r[k]) for k in r if k.startswith("bin")])
    if per:
        bins = [k for k in next(csv.DictReader(open(glob.glob(os.path.join(out, "per_direction", "*.csv"))[0])))
                if k.startswith("bin")]
        with open(os.path.join(out, "per_direction_mean.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "test", "n_runs"] + bins)
            for (base, test), vs in sorted(per.items()):
                mean = [round(statistics.mean(c), 2) for c in zip(*vs)]
                w.writerow([base, test, len(vs)] + mean)
    print(text)


if __name__ == "__main__":
    main()
