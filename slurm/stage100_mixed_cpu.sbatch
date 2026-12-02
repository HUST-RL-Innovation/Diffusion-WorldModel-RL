#!/usr/bin/env bash
#SBATCH --job-name=stage100_mixed
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-8%3
#SBATCH --output=logs/stage100_mixed_%A_%a.out
#SBATCH --error=logs/stage100_mixed_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
DIFFS=(4 8 4)
TRUSTDIFFS=(0.5 0.5 1.0)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
cfg=$((idx / 3))
diffn=${DIFFS[$cfg]}; td=${TRUSTDIFFS[$cfg]}
"${PYTHON_BIN}" -u scripts/stage100_mixed_proposal.py \
  --seed "$seed" --sac-candidates 4 --diff-candidates "$diffn" \
  --trust-sac 0.25 --trust-diff "$td" --episodes 50 --seed-start 150000 \
  --out-root runs/stage100/mixed_proposal
