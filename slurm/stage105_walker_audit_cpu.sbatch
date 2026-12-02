#!/usr/bin/env bash
#SBATCH --job-name=stage105_walker_audit
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage105_walker_audit_%A_%a.out
#SBATCH --error=logs/stage105_walker_audit_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${PYTHON_BIN}" -u scripts/stage105_walker_audit.py \
  --seed "$seed" --states 18 --candidates 32 --episodes 6 \
  --out "runs/stage105/walker_audit_s${seed}.csv"
