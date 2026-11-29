#!/usr/bin/env bash
#SBATCH --job-name=stage75_lunar_world
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage75_lunar_world_%A_%a.out
#SBATCH --error=logs/stage75_lunar_world_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage5_train_model.py \
  --config "configs/stage75_lunar_world_s${seed}.yaml" --device cpu
