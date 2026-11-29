#!/usr/bin/env bash
#SBATCH --job-name=stage79_latent_plan
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage79_latent_plan_%A_%a.out
#SBATCH --error=logs/stage79_latent_plan_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage79_latent_plan.py \
  --seeds "$seed" --episodes 100 --device cpu \
  --candidates 4 --horizon 3 --trust 0.5 \
  --out-root runs/stage79/latent_plan_eval
