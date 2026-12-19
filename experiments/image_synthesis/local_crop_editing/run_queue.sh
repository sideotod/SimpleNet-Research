#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/Projects/SimpleNet_Zoom2Train_1216"
cd "$ROOT"

exec 9>"$ROOT/.run.lock"
if ! flock -n 9; then
  echo "DUPLICATE_RUN_BLOCKED: $ROOT/.run.lock is already held" >&2
  exit 99
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TZ=Asia/Seoul

EDITOR_PY="$HOME/Projects/SimpleNet_s2_20261215/.editor/bin/python"
SIMPLENET_PY="$HOME/miniconda3/envs/simplenet/bin/python3"

trap 'rc=$?; echo "$rc" > "$ROOT/rc"; echo "$(date "+%F %T %Z") EXIT rc=$rc" >> "$ROOT/step_rc.log"' EXIT

run_step() {
  local cls="$1"
  local step="$2"
  shift 2
  local cdir="$ROOT/classes/$cls"
  echo "$(date '+%F %T %Z') START cls=$cls step=$step" | tee -a "$ROOT/step_rc.log"
  set +e
  "$@"
  local rc=$?
  set -e
  echo "$rc" > "$cdir/rc.$step"
  echo "$(date '+%F %T %Z') END cls=$cls step=$step rc=$rc" | tee -a "$ROOT/step_rc.log"
  if [ "$rc" -ne 0 ]; then
    echo "FAILED cls=$cls step=$step rc=$rc at $(date '+%F %T %Z')" > "$ROOT/FAILED_REASON.txt"
    exit "$rc"
  fi
}

for cls in cable leather transistor; do
  cdir="$ROOT/classes/$cls"
  if [ -f "$cdir/DONE" ]; then
    echo "$(date '+%F %T %Z') SKIP cls=$cls already DONE" | tee -a "$ROOT/step_rc.log"
    continue
  fi

  if [ ! -f "$cdir/generated.json" ]; then
    run_step "$cls" gen "$EDITOR_PY" -Bu "$ROOT/generate_local_crops.py" \
      --cls "$cls" --out "$cdir" \
      --target 200 --max-j 3 --max-nN 1800 --max-nD 1000 --max-wall 2700
  fi

  if [ ! -f "$cdir/kept.json" ]; then
    run_step "$cls" inspect "$SIMPLENET_PY" -Bu "$ROOT/inspect_local_crops.py" \
      --cls "$cls" --out "$cdir" --min-high-frac 0.375 --min-kept 100
  fi

  if [ ! -f "$cdir/teacher.json" ] || { [ ! -f "$cdir/report.json" ] && [ ! -f "$cdir/features_X_HN.npy" ]; }; then
    run_step "$cls" cache_bank "$SIMPLENET_PY" -Bu "$ROOT/build_cache_and_bank.py" \
      --cls "$cls" --out "$cdir"
  fi

  if [ ! -f "$cdir/f2_gd/40.pt" ] && [ ! -f "$cdir/report.json" ]; then
    run_step "$cls" train "$SIMPLENET_PY" -Bu "$ROOT/train_graded_distance.py" \
      --cls "$cls" --out "$cdir" --epochs 40 --steps 320 --save-from 21
  fi

  if [ ! -f "$cdir/report.json" ]; then
    run_step "$cls" eval "$SIMPLENET_PY" -Bu "$ROOT/evaluate_graded_distance.py" \
      --cls "$cls" --out "$cdir" --eval-from 21 --eval-to 40 --pro-from 36 --cleanup
  fi

  date '+%F %T %Z' > "$cdir/DONE"
  echo "$(date '+%F %T %Z') CLASS_DONE cls=$cls" | tee -a "$ROOT/step_rc.log"
done

date '+%F %T %Z' > "$ROOT/DONE"
echo "$(date '+%F %T %Z') ALL_DONE" | tee -a "$ROOT/step_rc.log"
