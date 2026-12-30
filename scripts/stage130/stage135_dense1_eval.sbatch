#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-23%12
#SBATCH --exclude=hepnode2
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s135_dense_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s135_dense_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/baseline_eval.py \
  --repo "$repo" --models-dir "${MODELS_DIR:?MODELS_DIR required}" --fqe-dir "${FQE_DIR:?FQE_DIR required}" \
  --out-dir "${OUT_DIR:?OUT_DIR required}" --protocol dense1 --index "$SLURM_ARRAY_TASK_ID" \
  --seed-base "${SEED_BASE:-84}" --half "${HALF:-6}" --task "${TASK:?TASK required}" --policy iql \
  --modes "${MODES:-F_H0}"
