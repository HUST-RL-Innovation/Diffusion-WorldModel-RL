#!/usr/bin/env bash
#SBATCH --job-name=stage42_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=08:00:00
#SBATCH --array=0-14%3
#SBATCH --output=stage42_train_%A_%a.out
#SBATCH --error=stage42_train_%A_%a.err

set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the project root}}"
: "${PYTHON_BIN:?Please submit using bash slurm/stage42_submit.sh after activating a Python environment}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

printf 'Slurm job %s task %s on %s | Python %s\n' "${SLURM_ARRAY_JOB_ID:-?}" "${SLURM_ARRAY_TASK_ID:-?}" "$(hostname)" "$PYTHON_BIN"
"$PYTHON_BIN" slurm/stage42_prepare.py task \
  --manifest runs/stage42_slurm/manifest.json \
  --index "${SLURM_ARRAY_TASK_ID:?}"
