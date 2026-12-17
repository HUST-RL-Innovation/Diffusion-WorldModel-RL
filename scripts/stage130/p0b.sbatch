#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-95%24
#SBATCH --time=00:30:00
#SBATCH --output=logs/p0b_%A_%a.out
#SBATCH --error=logs/p0b_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
run="$HOME/workspace/Diffusion-WorldModel-RL/runs/stage130_p0b_frontback_20261217"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/p0b_front_back.py run \
  --repo "$repo" --run-dir "$run" \
  --models-dir "$HOME/workspace/Diffusion-WorldModel-RL/runs/stage120_r05_20261216/models" \
  --index "$SLURM_ARRAY_TASK_ID"
