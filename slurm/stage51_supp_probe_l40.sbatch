#!/usr/bin/env bash
#SBATCH --job-name=s51s_probe
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-8%1
#SBATCH --time=08:00:00
#SBATCH --output=stage51_supp_probe_%A_%a.out
#SBATCH --error=stage51_supp_probe_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
"$PYTHON_BIN" -u scripts/stage51_supp_probe.py --task-index "$SLURM_ARRAY_TASK_ID" --device cuda
