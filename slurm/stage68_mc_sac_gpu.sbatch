#!/usr/bin/env bash
#SBATCH --job-name=stage68_mc_sac
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-2%1
#SBATCH --output=logs/stage68_mc_sac_%A_%a.out
#SBATCH --error=logs/stage68_mc_sac_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/train_hybrid.py \
  --mode offline --config "configs/stage68_mc_sac_s${seed}.yaml" \
  --seed "$seed" --run-name "mc_sac_s${seed}" \
  --offline-updates 6000 --warmup-updates 1000 --device cuda
