#!/usr/bin/env bash
#SBATCH --job-name=stage75_lunar_planner
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage75_lunar_planner_%A_%a.out
#SBATCH --error=logs/stage75_lunar_planner_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage75_eval_lunar_planner.py \
  --seeds "$seed" --episodes 50 --device cpu \
  --candidates 8 --horizon 4 --trust 0.25 \
  --out-root runs/stage75/lunar_planner_eval
