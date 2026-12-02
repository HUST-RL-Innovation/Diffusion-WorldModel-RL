#!/usr/bin/env bash
#SBATCH --job-name=stage102_v2_primary
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --array=0-47%8
#SBATCH --output=logs/stage102_v2_primary_%A_%a.out
#SBATCH --error=logs/stage102_v2_primary_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
GRAVITIES=(10 12)
KS=(4 32)
TRUSTS=(none 1.0)
SOURCES=(diffusion sac)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
gravity=${GRAVITIES[$(((idx / 3) % 2))]}
k=${KS[$(((idx / 6) % 2))]}
trust=${TRUSTS[$(((idx / 12) % 2))]}
source=${SOURCES[$(((idx / 24) % 2))]}
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "${PYTHON_BIN}" -u scripts/stage102_protocol_v2.py \
  --seed "$seed" --gravity "$gravity" --source "$source" --trust "$trust" \
  --candidates "$k" --selector model --episodes 50 --seed-start 150000 \
  --out-root runs/stage102/protocol_v2_primary
