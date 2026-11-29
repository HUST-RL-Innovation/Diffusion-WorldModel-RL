#!/usr/bin/env bash
#SBATCH --job-name=stage74_sac_lunar
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=logs/stage74_sac_lunar_%j.out
#SBATCH --error=logs/stage74_sac_lunar_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${PYTHON_BIN}" -u scripts/train_sac.py \
  --config configs/stage74_sac_lunar_s43.yaml --device cpu
