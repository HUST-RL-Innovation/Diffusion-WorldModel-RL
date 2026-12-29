#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-23%12
#SBATCH --time=00:30:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s134_cql_holdout_eval_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s134_cql_holdout_eval_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/critic_cql_holdout.py \
  --repo "$repo" --root "$root" --out "$OUT_DIR" --index "$SLURM_ARRAY_TASK_ID"
