#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-1%2
#SBATCH --nodelist=hepnode1,hepnode3
#SBATCH --time=05:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s135_ant_iql_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s135_ant_iql_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then task=umaze; else task=medium_diverse; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage76_train_iql.py \
  --config "$root/runs/stage135_antmaze/configs/iql_antmaze_${task}_s134.yaml" \
  --device cuda --kostrikov-iql --reward-shift -1.0 --gaussian-actor
