#!/usr/bin/env bash
#SBATCH --job-name=stage94_refine_dev
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=logs/stage94_refine_dev_%A_%a.out
#SBATCH --error=logs/stage94_refine_dev_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
SAMPLES=(4 8 8 4)
SIGMAS=(0.1 0.1 0.25 0.25)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
cfg=$((idx / 3))
m=${SAMPLES[$cfg]}; sigma=${SIGMAS[$cfg]}
"${PYTHON_BIN}" -u scripts/stage94_local_refine.py \
  --seed "$seed" --gravity 10 --samples "$m" --sigma "$sigma" --alpha 0.5 \
  --episodes 20 --seed-start 151000 --out-root runs/stage94/local_refine_dev
