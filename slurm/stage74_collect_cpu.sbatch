#!/usr/bin/env bash
#SBATCH --job-name=stage74_collect
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/stage74_collect_%j.out
#SBATCH --error=logs/stage74_collect_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
"${PYTHON_BIN}" -u scripts/stage74_collect_lunar.py
