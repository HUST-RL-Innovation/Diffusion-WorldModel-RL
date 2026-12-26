#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-47%24
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/repair_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/repair_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/repair_eval.py \
  --repo "$repo" --models-dir "$MODELS_DIR" --out-dir "$OUT_DIR" --protocol "${PROTOCOL:-standard}" \
  --index "$SLURM_ARRAY_TASK_ID" --tau "${TAU:-0.10}" --ks "${KS:-1.05}" --kq "${KQ:-1.25}" --dd "${DD:-0.00001}" \
  --max-overrides "${MAX_OVERRIDES:-1000000}" --seed-base "${SEED_BASE:-84}" --half "${HALF:-6}"
