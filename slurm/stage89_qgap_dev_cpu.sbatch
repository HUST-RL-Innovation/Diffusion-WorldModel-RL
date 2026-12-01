#!/usr/bin/env bash
#SBATCH --job-name=stage89_qgap_dev
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=logs/stage89_qgap_dev_%A_%a.out
#SBATCH --error=logs/stage89_qgap_dev_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
THRESHOLDS=(0.05 0.1 0.2 0.5)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
threshold=${THRESHOLDS[$((idx / 3))]}
"${PYTHON_BIN}" -u scripts/stage89_adaptive_qgap.py \
  --seed "$seed" --gravity 10 --threshold "$threshold" --alpha 0.5 \
  --episodes 20 --seed-start 151000 --out-root runs/stage89/qgap_dev
