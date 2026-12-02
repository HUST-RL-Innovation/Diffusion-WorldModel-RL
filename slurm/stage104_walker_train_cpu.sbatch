#!/usr/bin/env bash
#SBATCH --job-name=stage104_walker_train
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage104_walker_train_%A_%a.out
#SBATCH --error=logs/stage104_walker_train_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${PYTHON_BIN}" -u scripts/stage73_train_td3bc.py --config "configs/stage104_td3bc_walker_s${seed}.yaml" --device cpu
"${PYTHON_BIN}" -u scripts/train_policy.py --config "configs/stage104_diffusion_bc_walker_s${seed}.yaml" --device cpu
"${PYTHON_BIN}" -u scripts/stage5_train_model.py --config "configs/stage104_world_walker_s${seed}.yaml" --device cpu
