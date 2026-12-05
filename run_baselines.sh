#!/bin/bash
# Conventional baselines and one-to-one matched evaluation (JAISE revision).
#
# 1. code/baselines.py: connected components and centroid clustering (mean
#    shift, DBSCAN), no training; their only parameter is chosen on the
#    synthetic validation set, then they are scored on the real data.
# 2. code/evaluate_matched.py: scores every trained model it finds with the
#    same metrics, on the real held-out test set and on the synthetic
#    validation set:
#      results/<row>/models/<row>.pt                 (run_table3_final.sh)
#      results_seeds/<cond>/seed<k>/models/*.pt      (run_table3_seeds.sh)
#    Missing models are simply skipped.
#
# Jobs run in parallel on the CPU (mean shift dominates; no GPU used),
# JOBS at a time (default: number of cores). The baselines take about
# 30-40 minutes, each model evaluation a few minutes.
#
# Output in results_baselines/:
#   baselines.txt, baselines_tuning.txt   baseline results / parameter search
#   models/<name>_<set>.{txt,csv}         one file per model and data set
#   summary.txt, summary.csv              mean +- sd over seeds per condition
#
# Usage: ./run_baselines.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/results_baselines"
JOBS="${JOBS:-$(nproc)}"
# one thread per process: the networks are tiny, and PyTorch/NumPy would
# otherwise start one thread per core in each of the parallel processes
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT/models"
rm -f "$OUT"/models/*.csv   # CSVs are appended to; start clean

python3 "$HERE/code/baselines.py" \
  --tune "$HERE/data/val_synthetic.txt" \
  --eval "$HERE/data/real_heldout_test.txt" "$HERE/data/real_scarce.txt" \
  > "$OUT/baselines.txt" 2> "$OUT/baselines_tuning.txt" &
BASE_PID=$!

arch_of () {
  case "$1" in row4|row4_robinson_anisotropic) echo anisotropic ;; *) echo isotropic ;; esac
}

# job list: "label arch model name"
LIST=""
for NAME in row1_real_only row2_narrow_isotropic row3_naive360_isotropic row4_robinson_anisotropic; do
  M="$HERE/results/$NAME/models/$NAME.pt"
  [ -f "$M" ] && LIST+="${NAME%%_*}_single $(arch_of "$NAME") $M $NAME"$'\n'
done
for M in "$HERE"/results_seeds/*/seed*/models/*.pt; do
  [ -f "$M" ] || continue
  COND="$(basename "$(dirname "$(dirname "$(dirname "$M")")")")"
  SEED="$(basename "$(dirname "$(dirname "$M")")")"
  LIST+="$COND $(arch_of "$COND") $M ${COND}_$SEED"$'\n'
done
N=$(printf '%s' "$LIST" | grep -c . || true)
echo "$(date +%H:%M) baselines started; $N trained models found, $JOBS parallel jobs"

eval_one () {
  LABEL="$1"; ARCH="$2"; MODEL="$3"; NAME="$4"
  for SET in real_heldout_test val_synthetic; do
    python3 "$HERE/code/evaluate_matched.py" --data "$HERE/data/$SET.txt" \
      --model "$ARCH:$MODEL" --label "$LABEL" --csv "$OUT/models/${NAME}_$SET.csv" \
      > "$OUT/models/${NAME}_$SET.txt" 2>&1 \
      && echo "$(date +%H:%M) $NAME $SET: done" \
      || echo "$(date +%H:%M) $NAME $SET: FAILED, see $OUT/models/${NAME}_$SET.txt"
  done
}
export -f eval_one
export HERE OUT
[ "$N" -gt 0 ] && printf '%s' "$LIST" | xargs -P "$JOBS" -L 1 bash -c 'eval_one "$@"' _

wait $BASE_PID && echo "$(date +%H:%M) baselines: done"

# mean and standard deviation over seeds, per condition, data set and IoU
python3 - "$OUT" <<'EOF'
import csv, glob, os, statistics, sys
out = sys.argv[1]
groups = {}
for f in glob.glob(os.path.join(out, "models", "*.csv")):
    for r in csv.DictReader(open(f)):
        key = (r["label"], r["data"], float(r["iou_threshold"]))
        groups.setdefault(key, []).append(r)
order = ["row1", "row2", "row3", "row4", "row4b"]
def rank(label):
    base = label.replace("_single", "")
    return (order.index(base) if base in order else 99, label)
rows, lines = [], []
for data in sorted({k[1] for k in groups}):
    lines.append(f"\n== {data}  (mean +- sd over seeds; *_single = run_table3_final.sh)")
    lines.append(f"{'condition':14s} {'n':>2s} {'IoU':>4s} {'legacy':>13s} {'precision':>13s} "
                 f"{'recall':>13s} {'F1':>13s}  #gt/#pred")
    for label in sorted({k[0] for k in groups if k[1] == data}, key=rank):
        for thr in sorted({k[2] for k in groups if k[:2] == (label, data)}):
            rs = groups[(label, data, thr)]
            row = {"condition": label, "data": data, "iou_threshold": thr, "n_models": len(rs)}
            cells = []
            for m in ["legacy", "precision", "recall", "f1"]:
                v = [float(r[m]) for r in rs]
                mu, sd = statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)
                row[f"mean_{m}"], row[f"sd_{m}"] = round(mu, 4), round(sd, 4)
                cells.append(f"{mu:.3f} +- {sd:.3f}")
            preds = "/".join(r["n_pred"] for r in rs)
            rows.append(row)
            lines.append(f"{label:14s} {len(rs):2d} {thr:4.2f} " + " ".join(f"{c:>13s}" for c in cells)
                         + f"  {rs[0]['n_gt']}/{preds}")
if rows:
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
text = "\n".join(lines).lstrip("\n") + "\n" if lines else "no trained models found\n"
open(os.path.join(out, "summary.txt"), "w").write(text)
print(text)
print("baselines (no training):", os.path.join(out, "baselines.txt"))
EOF
