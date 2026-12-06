#!/bin/bash
# Walking-direction experiments (see code/direction.py, code/train_direction.py).
#
# 1. conventional baseline on the test scenes of every condition
# 2. for every training condition, architecture and seed: train the network
#    on that condition and test it on the test scenes of every condition
#
# Results: results_direction/metrics/<model>.csv and per_direction/<model>.csv,
# combined by code/summarize_direction.py into results_direction/summary.txt;
# logs in results_direction/logs/.
# Finished runs (log ends with a result line for every test condition) are
# skipped, so the script can be restarted.
#
# Env: CONDS  training conditions (default: all folders in data/direction)
#      ARCHS  (default "isotropic oriented")
#      SEEDS  (default "1 2 3")
#      EPOCHS (default 30)
#      GPUS   (default "0 1"), PER_GPU (default 2)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="$HERE/data/direction"
OUT="${OUT:-$HERE/results_direction}"
CONDS="${CONDS:-$(ls "$DATA")}"
ARCHS="${ARCHS:-isotropic oriented}"
SEEDS="${SEEDS:-1 2 3}"
EPOCHS="${EPOCHS:-30}"
GPUS="${GPUS:-0 1}"
PER_GPU="${PER_GPU:-2}"
TESTS=$(for c in $(ls "$DATA"); do echo -n "$DATA/$c "; done)
N_TESTS=$(ls "$DATA" | wc -l)
mkdir -p "$OUT/logs"
export HERE OUT EPOCHS TESTS N_TESTS PYTHONUNBUFFERED=1

done_log () { [ -f "$1" ] && [ "$(grep -c ' on .*: n=' "$1")" -ge "$N_TESTS" ]; }
export -f done_log

LOG="$OUT/logs/baseline.log"
if ! done_log "$LOG"; then
  echo "$(date +%H:%M) baseline"
  (cd "$HERE/code" && python3 train_direction.py --method baseline --test $TESTS --out "$OUT" > "$LOG" 2>&1)
fi

run_one () {
  COND="$1"; ARCH="$2"; SEED="$3"; GPU="$4"
  LOG="$OUT/logs/${ARCH}_${COND}_seed$SEED.log"
  if done_log "$LOG"; then echo "$(date +%H:%M) $ARCH $COND seed $SEED: already done"; return; fi
  echo "$(date +%H:%M) $ARCH $COND seed $SEED: start on GPU $GPU"
  (cd "$HERE/code" && CUDA_VISIBLE_DEVICES="$GPU" python3 train_direction.py --method network \
     --arch "$ARCH" --train "$HERE/data/direction/$COND" --test $TESTS \
     --epochs "$EPOCHS" --seed "$SEED" --out "$OUT" > "$LOG" 2>&1) \
    && echo "$(date +%H:%M) $ARCH $COND seed $SEED: done" \
    || echo "$(date +%H:%M) $ARCH $COND seed $SEED: FAILED, see $LOG"
}
export -f run_one

set -- $GPUS
NGPU=$#
I=0
JOBS=""
for COND in $CONDS; do
  for ARCH in $ARCHS; do
    for SEED in $SEEDS; do
      GPU=$(echo $GPUS | cut -d' ' -f$((I % NGPU + 1))); I=$((I + 1))
      JOBS+="$COND $ARCH $SEED $GPU"$'\n'
    done
  done
done
printf '%s' "$JOBS" | xargs -P $((NGPU * PER_GPU)) -L 1 bash -c 'run_one "$@"' _
(cd "$HERE/code" && python3 summarize_direction.py "$OUT")
