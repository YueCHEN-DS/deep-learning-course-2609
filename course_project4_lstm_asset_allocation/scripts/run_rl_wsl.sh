#!/usr/bin/env bash
# Run an isolated RL training job; frozen artifacts and web assets are read-only inputs.
# Override QUANT_RL_HOME to relocate the workspace (defaults to ./rl_workspace).
set -euo pipefail
TASK_ROOT="${QUANT_RL_HOME:-$PWD/rl_workspace}"
RUN_ID="${1:-20261022-rl-01}"
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo 'Invalid run ID' >&2
  exit 2
fi

mkdir -p "$TASK_ROOT/jobs" "$TASK_ROOT/runs" "$TASK_ROOT/logs"
exec 9>"$TASK_ROOT/jobs/$RUN_ID.lock"
flock -n 9 || { echo 'This run already has an active trainer' >&2; exit 1; }
printf '%s\n' "$$" > "$TASK_ROOT/jobs/$RUN_ID.pid"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1

RESUME_ARGS=()
if [[ -e "$TASK_ROOT/runs/$RUN_ID/status.json" ]]; then
  RESUME_ARGS=(--resume)
fi

exec timeout --signal=TERM --kill-after=30s 12h \
  python -m src.rl.train \
  --data data/market_data.csv \
  --run-dir "$TASK_ROOT/runs/$RUN_ID" --device cuda --max-hours 12 \
  --publication-seconds 5400 --epochs 30 "${RESUME_ARGS[@]}"
