#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-11%6
#SBATCH --time=00:40:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/iql_dose_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/iql_dose_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
root="$HOME/workspace/Diffusion-WorldModel-RL"
tag="${TAG:?TAG required}"; half=${HALF:-6}
id="$SLURM_ARRAY_TASK_ID"; m=$id
if [ "$m" -lt "$half" ]; then task=walker; seed=$((84+m)); else task=hopper; seed=$((84+m-half)); fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_stage13.py \
  --role iql --task "$task" --seed "$seed" --repo "$repo" \
  --config-dir "$root/runs/stage130${tag}/configs" --output-root "$root" --profile full \
  --tag "$tag" --device cuda
