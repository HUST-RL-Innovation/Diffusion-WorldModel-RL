#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-11%4
#SBATCH --time=00:50:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s132_hc_iql_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s132_hc_iql_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
seed=$((96+SLURM_ARRAY_TASK_ID)); stage="${STAGE:-200k}"
if [ "$stage" = "12k" ]; then cfg="$root/runs/stage132_holdout_hc_12k/configs"; else cfg="$root/runs/stage132_holdout_hc/configs"; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_stage13.py \
  --role iql --task halfcheetah --seed "$seed" --repo "$repo" \
  --config-dir "$cfg" --output-root "$root" --profile full --tag _holdout_hc --device cuda
