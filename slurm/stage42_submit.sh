#!/usr/bin/env bash
# Run from anywhere AFTER conda activate rl_env:
#     bash slurm/stage42_submit.sh
# Optional: MAX_PARALLEL=5 bash slurm/stage42_submit.sh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_DIR
cd "$PROJECT_DIR"

# Resolve the ACTIVE environment's Python to an absolute path so Slurm compute
# nodes use the same environment. All nodes must see that path (shared filesystem).
if [[ -z "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$(command -v python || true)"
fi
if [[ -z "$PYTHON_BIN" ]]; then
  echo "No python found. Activate your remote conda env or export PYTHON_BIN=/path/to/python" >&2
  exit 1
fi
PYTHON_BIN="$($PYTHON_BIN -c 'import sys;print(sys.executable)')"
export PYTHON_BIN
printf 'Project: %s\nPython: %s\n' "$PROJECT_DIR" "$PYTHON_BIN"
"$PYTHON_BIN" -c 'import torch, yaml, numpy, gymnasium; print("Environment OK:", torch.__version__)'

# One process generates one manifest. Slurm tasks never write to the manifest.
"$PYTHON_BIN" slurm/stage42_prepare.py init \
  --config configs/stage42_pendulum.yaml \
  --offline-checkpoint checkpoints/hybrid/offline_stable_offline.pt \
  --variants baseline,q_norm,critic_delay,actor_anchor,combined \
  --seeds 42,43,44 \
  --online-steps 10000 \
  --eval-every 2000 \
  --eval-episodes 10 \
  --output-root runs/stage42_slurm \
  --checkpoint-root checkpoints/stage42_slurm

MAX_PARALLEL="${MAX_PARALLEL:-3}"
if ! [[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_PARALLEL must be a positive integer" >&2
  exit 1
fi
JOB_ID="$(sbatch --parsable --array="0-14%${MAX_PARALLEL}" slurm/stage42_train_cpu.sbatch)"
JOB_ID="${JOB_ID%%;*}"
if ! [[ "$JOB_ID" =~ ^[0-9]+$ ]]; then
  echo "Invalid training job id from sbatch: $JOB_ID" >&2
  exit 1
fi
EVAL_JOB="$(sbatch --parsable --dependency="afterok:${JOB_ID}" slurm/stage42_eval_cpu.sbatch)"
EVAL_JOB="${EVAL_JOB%%;*}"
printf '\nSubmitted Stage4.2:\n  Train Array ID: %s (15 independent jobs, max concurrency %s)\n  Eval Job ID:    %s (starts only after all 15 succeeded)\n' "$JOB_ID" "$MAX_PARALLEL" "$EVAL_JOB"
printf 'Monitor: squeue -u "$USER"\nLogs:    stage42_train_%s_*.out and stage42_eval_%s.out\n' "$JOB_ID" "$EVAL_JOB"
