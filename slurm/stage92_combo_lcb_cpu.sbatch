#!/usr/bin/env bash
#SBATCH --job-name=stage92_combo_lcb
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-5%3
#SBATCH --output=logs/stage92_combo_lcb_%A_%a.out
#SBATCH --error=logs/stage92_combo_lcb_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
GRAVITIES=(10 12)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
gravity=${GRAVITIES[$((idx / 3))]}
"${PYTHON_BIN}" -u scripts/stage92_combo_lcb.py \
  --seed "$seed" --gravity "$gravity" --threshold 0.2 --beta 1.0 --alpha 0.5 \
  --episodes 50 --seed-start 150000 --out-root runs/stage92/combo_lcb_final
