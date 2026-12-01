#!/usr/bin/env bash
#SBATCH --job-name=stage90_combo_dev
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage90_combo_dev_%A_%a.out
#SBATCH --error=logs/stage90_combo_dev_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage90_combined_adaptive.py \
  --seed "$seed" --gravity 10 --qgap-threshold 0.2 --disagreement-threshold 0.003 --mode or \
  --alpha 0.5 --episodes 20 --seed-start 151000 --out-root runs/stage90/combo_dev
