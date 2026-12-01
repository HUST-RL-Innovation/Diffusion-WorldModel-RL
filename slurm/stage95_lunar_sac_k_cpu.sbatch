#!/usr/bin/env bash
#SBATCH --job-name=stage95_lunar_sac_k
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=logs/stage95_lunar_sac_k_%A_%a.out
#SBATCH --error=logs/stage95_lunar_sac_k_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
KS=(4 8 16 32)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
k=${KS[$((idx / 3))]}
"${PYTHON_BIN}" -u scripts/stage95_lunar_sac_k.py \
  --seed "$seed" --candidates "$k" --episodes 50 --seed-start 150000 \
  --out-root runs/stage95/lunar_sac_k
