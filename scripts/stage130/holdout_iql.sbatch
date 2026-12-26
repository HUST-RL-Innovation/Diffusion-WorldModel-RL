#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-23%6
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/iql_holdout_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/iql_holdout_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"
if [ "$id" -lt 12 ]; then task=walker; seed=$((96+id)); else task=hopper; seed=$((96+id-12)); fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_stage13.py \
  --role iql --task "$task" --seed "$seed" --repo "$repo" \
  --config-dir "$root/runs/stage130_holdout/configs" --output-root "$root" --profile full \
  --tag _holdout --device cuda
