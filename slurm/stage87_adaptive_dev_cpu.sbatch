#!/usr/bin/env bash
#SBATCH --job-name=stage87_adapt_dev
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=logs/stage87_adapt_dev_%A_%a.out
#SBATCH --error=logs/stage87_adapt_dev_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
THRESHOLDS=(0.001 0.003 0.005 0.01)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
threshold=${THRESHOLDS[$((idx / 3))]}
"${PYTHON_BIN}" -u scripts/stage87_adaptive_k.py \
  --seed "$seed" --gravity 10 --threshold "$threshold" --alpha 0.5 \
  --episodes 20 --seed-start 151000 --out-root runs/stage87/adaptive_dev
