#!/usr/bin/env bash
#SBATCH --job-name=stage77_safe003
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage77_safe003_%A_%a.out
#SBATCH --error=logs/stage77_safe003_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage75_eval_lunar_planner.py \
  --seeds "$seed" --episodes 50 --device cpu \
  --candidates 8 --horizon 4 --trust 0.25 --safe-threshold 0.03 \
  --policies safe_sac --out-root runs/stage77/safe_eval_003
