#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-95%24
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/eval_ablation_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/eval_ablation_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"
HALF=${HALF:-12}
N_MODELS=${N_MODELS:-24}
if [ "${EVAL_MODE:-standard}" = "cal" ]; then
  LIMIT=$((N_MODELS * 2))
else
  LIMIT=$((N_MODELS * 4))
fi
if [ "$id" -ge "$LIMIT" ]; then
  exit 0
fi
if [ "${EVAL_MODE:-standard}" = "cal" ]; then
  m=$((id/2)); sh=$((id%2)); base=660000
else
  m=$((id/4)); sh=$((id%4)); base=650000
fi
task=walker; seed=$((84+m)); [ "$m" -ge "$HALF" ] && { task=hopper; seed=$((84+m-HALF)); }
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/gate1_eval.py \
  --repo "$repo" --models-dir "$MODELS_DIR" --out-dir "$OUT_DIR" \
  --protocol standard --world-kind done --task "$task" --seed "$seed" --shard "$sh" --resets-base "$base"
