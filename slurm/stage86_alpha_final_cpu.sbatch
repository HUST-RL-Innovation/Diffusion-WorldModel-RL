#!/usr/bin/env bash
#SBATCH --job-name=stage86_alpha_final
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=logs/stage86_alpha_final_%A_%a.out
#SBATCH --error=logs/stage86_alpha_final_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
GRAVITIES=(10 12)
ALPHAS=(0.5 1.0)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
gravity=${GRAVITIES[$(((idx / 3) % 2))]}
alpha=${ALPHAS[$((idx / 6))]}
"${PYTHON_BIN}" -u scripts/stage86_qalpha.py \
  --seed "$seed" --gravity "$gravity" --alpha "$alpha" --episodes 50 --seed-start 150000 \
  --out-root runs/stage86/alpha_final
