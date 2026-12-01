#!/usr/bin/env bash
#SBATCH --job-name=stage97_2x2
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --array=0-47%3
#SBATCH --output=logs/stage97_2x2_%A_%a.out
#SBATCH --error=logs/stage97_2x2_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
GRAVITIES=(10 12)
KS=(4 32)
SOURCES=(sac diffusion)
TRUSTS=(none 1.0)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
gravity=${GRAVITIES[$(((idx / 3) % 2))]}
k=${KS[$(((idx / 6) % 2))]}
source=${SOURCES[$(((idx / 12) % 2))]}
trust=${TRUSTS[$(((idx / 24) % 2))]}
"${PYTHON_BIN}" -u scripts/stage97_proposal_trust.py \
  --seed "$seed" --gravity "$gravity" --source "$source" --trust "$trust" \
  --candidates "$k" --episodes 50 --seed-start 150000 \
  --out-root runs/stage97/proposal_trust
