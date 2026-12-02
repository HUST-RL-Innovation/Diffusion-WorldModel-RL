#!/usr/bin/env bash
#SBATCH --job-name=stage101_td3bc_prior
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --array=0-11%3
#SBATCH --output=logs/stage101_td3bc_prior_%A_%a.out
#SBATCH --error=logs/stage101_td3bc_prior_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
WEIGHTS=(0 0.05 0.1 0.25)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
w=${WEIGHTS[$((idx / 3))]}
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "${PYTHON_BIN}" -u scripts/stage73_train_td3bc.py \
  --config "configs/stage101_td3bc_prior_w${w}_s${seed}.yaml" --device cpu
