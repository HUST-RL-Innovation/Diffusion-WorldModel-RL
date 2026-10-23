#!/usr/bin/env bash
#SBATCH --job-name=stage67_cql
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage67_cql_%A_%a.out
#SBATCH --error=logs/stage67_cql_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/train_hybrid.py \
  --mode offline --config configs/hybrid_pendulum.yaml \
  --seed "$seed" --run-name "stage67_cql_s${seed}" \
  --offline-updates 6000 --warmup-updates 1000 --device cpu
