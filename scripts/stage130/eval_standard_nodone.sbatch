#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-95%24
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/eval_std_nodone_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/eval_std_nodone_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"; m=$((id/4)); sh=$((id%4))
if [ "$m" -lt 12 ]; then task=walker; seed=$((84+m)); else task=hopper; seed=$((84+m-12)); fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/gate1_eval.py \
  --repo "$repo" --models-dir "$root/checkpoints/stage130" \
  --out-dir "$root/runs/stage130_eval/test_standard_nodone" \
  --protocol standard --world-kind nodone --task "$task" --seed "$seed" --shard "$sh" --resets-base 650000
