#!/usr/bin/env bash
#SBATCH --job-name=stage63a_train_cpu
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --array=0-17%8
#SBATCH --output=logs/stage63a_train_cpu_%A_%a.out
#SBATCH --error=logs/stage63a_train_cpu_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${PYTHON_BIN}" -u scripts/stage63_a.py task --mode train --index "${SLURM_ARRAY_TASK_ID:?}" --device cpu
