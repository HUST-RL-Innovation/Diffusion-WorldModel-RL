#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-19%20
#SBATCH --time=00:30:00
#SBATCH --output=logs/p0_loop_%A_%a.out
#SBATCH --error=logs/p0_loop_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL"
run="$repo/runs/stage119_p0_eval_20261216"
fqe="$repo/runs/stage119_p0_fqe_20261216"
eval_id=$((SLURM_ARRAY_TASK_ID / 4))
k_idx=$((SLURM_ARRAY_TASK_ID % 4))
k=(4 8 16 32)
cd "$run"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u code/p0_loop.py \
  --repo "$repo" --run-dir "$fqe" --models-dir "$repo/runs/stage118_range_20261215/models" \
  --evaluator "$eval_id" --k "${k[$k_idx]}" --resets 16 \
  --out "$run/summary/loop_e${eval_id}_k${k[$k_idx]}.csv"
