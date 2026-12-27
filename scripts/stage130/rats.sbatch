#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-47%48
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/rats_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/rats_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"
EXTRA=()
[ -n "${TASK:-}" ] && EXTRA+=(--task "$TASK")
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/rats_eval.py \
  --repo "$repo" --models-dir "$MODELS_DIR" --fqe-dir "$FQE_DIR" --out-dir "$OUT_DIR" \
  --protocol "${PROTOCOL:-standard}" --index "$SLURM_ARRAY_TASK_ID" --seed-base "${SEED_BASE:-84}" --half "${HALF:-6}" \
  --betas "${BETAS:-0.5,1.0,1.5,2.0}" --cooldown "${COOLDOWN:-5}" --pool-mode "${POOL_MODE:-mix}" \
  --tag "${TAG:-RATS}" --filter "${FILTER:-wm}" --kappa-s "${KAPPA_S:-1.05}" --delta-d "${DELTA_D:-0.00001}" \
  --eps-s "${EPS_S:-0.00001}" --eps-q "${EPS_Q:-0.000001}" --k-local "${K_LOCAL:-8}" --k-ddpm "${K_DDPM:-16}" \
  --proj-radius "${PROJ_RADIUS:-0.30}" --ddpm-budget "${DDPM_BUDGET:-1000000}" \
  --budget-fallback "${BUDGET_FALLBACK:-anchor}" "${EXTRA[@]}"
