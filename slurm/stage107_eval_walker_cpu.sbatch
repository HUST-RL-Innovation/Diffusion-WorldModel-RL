#!/usr/bin/env bash
#SBATCH --job-name=stage107_eval_walker
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-5%3
#SBATCH --output=logs/stage107_eval_%A_%a.out
#SBATCH --error=logs/stage107_eval_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
POLICIES=(iql td3bc)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
policy=${POLICIES[$((idx / 3))]}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${PYTHON_BIN}" -u scripts/stage107_eval_walker.py \
  --policy "$policy" --seed "$seed" --episodes 100 \
  --out "runs/stage107/eval_walker/${policy}/s${seed}/episodes.csv"
