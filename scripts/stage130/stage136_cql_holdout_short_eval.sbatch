#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-143%64
#SBATCH --exclude=hepnode2
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_holdshort_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_holdshort_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
offset="${OFFSET:-0}"; idx=$((offset + SLURM_ARRAY_TASK_ID))
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/stage136_cql_holdout_short_eval.py \
  --repo "$repo" --root "$root" --out "$root/runs/stage136_cql_holdout_short/raw" \
  --index "$idx" --cql-tag "${CQL_TAG:-margin_a0.01}" --tasks "${TASKS:-hopper,walker,halfcheetah}"
