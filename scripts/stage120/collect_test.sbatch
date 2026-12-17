#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-383%24
#SBATCH --time=00:30:00
#SBATCH --output=logs/test_%A_%a.out
#SBATCH --error=logs/test_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL"
run="$repo/runs/stage120_r07_20261216"
cd "$run"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u code/collect.py \
  --repo "$repo" --run-dir "$run" \
  --models-dir "$repo/runs/stage120_r05_20261216/models" \
  --matrix "$run/JOB_MATRIX.csv" --phase test --index "$SLURM_ARRAY_TASK_ID"
