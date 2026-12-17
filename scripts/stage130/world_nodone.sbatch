#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-23%6
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/world_nodone_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/world_nodone_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_stage13.py \
  --role world_nodone --index "$SLURM_ARRAY_TASK_ID" --repo "$repo" \
  --config-dir "$root/runs/stage130/configs" --output-root "$root" --profile full --device cuda
