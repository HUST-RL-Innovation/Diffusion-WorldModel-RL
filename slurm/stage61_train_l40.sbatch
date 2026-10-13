#!/usr/bin/env bash
#SBATCH --job-name=stage61_train
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --array=0-11%1
#SBATCH --output=logs/stage61_train_%A_%a.out
#SBATCH --error=logs/stage61_train_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
VARIANTS=(frozen diffusion_only world_diffusion conservative_full)
SEEDS=(43 44 45)
index=${SLURM_ARRAY_TASK_ID:?}
variant=${VARIANTS[$((index / 3))]}
seed=${SEEDS[$((index % 3))]}
"${PYTHON_BIN}" -u scripts/stage61_train.py --config "configs/stage61_${variant}_s${seed}.yaml" --device cuda
