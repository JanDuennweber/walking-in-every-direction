#!/bin/bash
# Conventional baselines and one-to-one matched evaluation (JAISE revision).
#
# 1. code/baselines.py: connected components and centroid clustering (mean
#    shift, DBSCAN), no training; their only parameter is chosen on the
#    synthetic validation set, then they are scored on the real data.
# 2. code/evaluate_matched.py: scores the trained models of
#    run_table3_final.sh with the same metrics, on the real held-out test
#    set and on the synthetic validation set. Needs results/<row>/models/
#    from run_table3_final.sh; rows without a model are skipped.
#
# All jobs run in parallel on the CPU (mean shift dominates; no GPU used).
# Takes about 30-40 minutes. Output: results_baselines/*.txt
#
# Usage: ./run_baselines.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/results_baselines"
mkdir -p "$OUT"

python3 "$HERE/code/baselines.py" \
  --tune "$HERE/data/val_synthetic.txt" \
  --eval "$HERE/data/real_heldout_test.txt" "$HERE/data/real_scarce.txt" \
  > "$OUT/baselines.txt" 2> "$OUT/baselines_tuning.txt" &

for ROW in row1_real_only:isotropic row2_narrow_isotropic:isotropic \
           row3_naive360_isotropic:isotropic row4_robinson_anisotropic:anisotropic; do
  NAME="${ROW%%:*}"; ARCH="${ROW##*:}"
  MODEL="$HERE/results/$NAME/models/$NAME.pt"
  if [ ! -f "$MODEL" ]; then
    echo "=== $NAME: no model at $MODEL, skipped"
    continue
  fi
  for SET in real_heldout_test val_synthetic; do
    python3 "$HERE/code/evaluate_matched.py" --data "$HERE/data/$SET.txt" \
      --model "$ARCH:$MODEL" > "$OUT/${NAME}_${SET}.txt" 2>&1 &
  done
done

wait
echo "done; results in $OUT:"
ls "$OUT"
