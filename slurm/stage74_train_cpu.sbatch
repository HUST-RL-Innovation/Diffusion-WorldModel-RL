#!/usr/bin/env bash
#SBATCH --job-name=stage74_train
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --array=0-8%3
#SBATCH --output=logs/stage74_train_%A_%a.out
#SBATCH --error=logs/stage74_train_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SEEDS=(43 44 45)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
kind=$((idx / 3))
if [ "$kind" -eq 0 ]; then
  "$PYTHON_BIN" -u scripts/train_mlp_bc.py --config "configs/stage74_lunar_mlp_bc_s${seed}.yaml" --device cpu
elif [ "$kind" -eq 1 ]; then
  "$PYTHON_BIN" -u scripts/train_policy.py --config "configs/stage74_lunar_diffusion_s${seed}.yaml" --device cpu
else
  "$PYTHON_BIN" -u scripts/stage73_train_td3bc.py --config "configs/stage74_lunar_td3bc_s${seed}.yaml" --device cpu
fi
