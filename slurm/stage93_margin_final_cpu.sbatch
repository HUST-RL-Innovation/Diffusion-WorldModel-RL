#!/usr/bin/env bash
#SBATCH --job-name=stage93_margin_final
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-5%3
#SBATCH --output=logs/stage93_margin_final_%A_%a.out
#SBATCH --error=logs/stage93_margin_final_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
GRAVITIES=(10 12)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
gravity=${GRAVITIES[$((idx / 3))]}
"${PYTHON_BIN}" -u scripts/stage93_margin_adaptive.py \
  --seed "$seed" --gravity "$gravity" --threshold 0.01 --alpha 0.5 \
  --episodes 50 --seed-start 150000 --out-root runs/stage93/margin_final
