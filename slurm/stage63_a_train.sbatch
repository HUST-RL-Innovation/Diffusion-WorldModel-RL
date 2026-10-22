#!/usr/bin/env bash
#SBATCH --job-name=stage63a_train
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --array=0-17%1
#SBATCH --output=logs/stage63a_train_%A_%a.out
#SBATCH --error=logs/stage63a_train_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
"${PYTHON_BIN}" -u scripts/stage63_a.py task --mode train --index "${SLURM_ARRAY_TASK_ID:?}" --device cuda
