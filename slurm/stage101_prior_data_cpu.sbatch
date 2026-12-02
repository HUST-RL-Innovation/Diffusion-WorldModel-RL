#!/usr/bin/env bash
#SBATCH --job-name=stage101_prior_data
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage101_prior_data_%A_%a.out
#SBATCH --error=logs/stage101_prior_data_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "${PYTHON_BIN}" -u scripts/stage101_make_diffusion_prior.py \
  --seed "$seed" --out "data/stage101/diffusion_prior_s${seed}.npz"
