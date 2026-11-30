#!/usr/bin/env bash
#SBATCH --job-name=stage81_latent_value
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage81_latent_value_%A_%a.out
#SBATCH --error=logs/stage81_latent_value_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage79_latent_plan.py \
  --seeds "$seed" --episodes 100 --device cpu \
  --candidates 4 --horizon 3 --trust 0.5 --terminal-q \
  --out-root runs/stage81/latent_plan_value_eval
