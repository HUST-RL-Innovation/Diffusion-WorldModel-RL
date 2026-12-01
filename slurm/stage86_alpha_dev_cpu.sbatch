#!/usr/bin/env bash
#SBATCH --job-name=stage86_alpha_dev
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-14%3
#SBATCH --output=logs/stage86_alpha_dev_%A_%a.out
#SBATCH --error=logs/stage86_alpha_dev_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
ALPHAS=(0 0.5 1 1.5 2)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
alpha=${ALPHAS[$((idx / 3))]}
"${PYTHON_BIN}" -u scripts/stage86_qalpha.py \
  --seed "$seed" --gravity 10 --alpha "$alpha" --episodes 20 --seed-start 151000 \
  --out-root runs/stage86/alpha_dev
