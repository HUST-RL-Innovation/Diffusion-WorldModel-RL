#!/usr/bin/env bash
#SBATCH --job-name=stage51_train
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-8%1
#SBATCH --time=24:00:00
#SBATCH --output=stage51_train_%A_%a.out
#SBATCH --error=stage51_train_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
"$PYTHON_BIN" -u scripts/stage51_run.py --mode train --task-index "${SLURM_ARRAY_TASK_ID}" --device cuda
