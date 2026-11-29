#!/usr/bin/env bash
#SBATCH --job-name=stage77_calib
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage77_calib_%A_%a.out
#SBATCH --error=logs/stage77_calib_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage77_calibrate_lunar_safe.py \
  --seeds "$seed" --episodes 50 --seed-start 145000 --device cpu \
  --out "runs/stage77/safe_calibration/s${seed}"
