#!/usr/bin/env bash
#SBATCH --job-name=stage85_lunar_k
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=logs/stage85_lunar_k_%A_%a.out
#SBATCH --error=logs/stage85_lunar_k_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
KS=(4 8 16 32)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
k=${KS[$((idx / 3))]}
"${PYTHON_BIN}" -u scripts/stage75_eval_lunar_planner.py \
  --seeds "$seed" --episodes 50 --device cpu \
  --candidates "$k" --horizon 4 --trust 0.25 \
  --policies planner_diffusion \
  --out-root "runs/stage85/lunar_closed_loop_k/K${k}"
