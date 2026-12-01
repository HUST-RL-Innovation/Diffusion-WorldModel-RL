#!/usr/bin/env bash
#SBATCH --job-name=stage91_qlcb_dev
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=logs/stage91_qlcb_dev_%A_%a.out
#SBATCH --error=logs/stage91_qlcb_dev_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
BETAS=(0.1 0.25 0.5 1.0)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
beta=${BETAS[$((idx / 3))]}
"${PYTHON_BIN}" -u scripts/stage91_q_lcb.py \
  --seed "$seed" --gravity 10 --beta "$beta" --alpha 0.5 --candidates 32 \
  --episodes 20 --seed-start 151000 --out-root runs/stage91/q_lcb_dev
