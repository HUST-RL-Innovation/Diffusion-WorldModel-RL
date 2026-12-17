#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-4%5
#SBATCH --time=00:20:00
#SBATCH --output=logs/p0_fit_%A_%a.out
#SBATCH --error=logs/p0_fit_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL"
run="$repo/runs/stage119_p0_fqe_20261216"
cd "$run"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u code/p0_fit.py \
  --index "$SLURM_ARRAY_TASK_ID" --repo "$repo" --run-dir "$run" \
  --models-dir "$repo/runs/stage118_range_20261215/models" --task hopper --actor-seed 52
