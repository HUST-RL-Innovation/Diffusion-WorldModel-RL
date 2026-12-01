#!/usr/bin/env bash
#SBATCH --job-name=stage83_k
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --array=0-23%3
#SBATCH --output=logs/stage83_k_%A_%a.out
#SBATCH --error=logs/stage83_k_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
GRAVITIES=(10 12)
KS=(4 8 16 32)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
gravity=${GRAVITIES[$(((idx / 3) % 2))]}
k=${KS[$((idx / 6))]}
"${PYTHON_BIN}" -u scripts/stage83_closed_loop_k.py \
  --seed "$seed" --gravity "$gravity" --candidates "$k" --episodes 50 \
  --out-root runs/stage83/closed_loop_k
