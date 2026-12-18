#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-11%24
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/fqe_dose_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/fqe_dose_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
root="$HOME/workspace/Diffusion-WorldModel-RL"
tag="${TAG:?TAG required}"; half=${HALF:-6}
id="$SLURM_ARRAY_TASK_ID"; m=$id
if [ "$m" -lt "$half" ]; then task=walker; seed=$((84+m)); else task=hopper; seed=$((84+m-half)); fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_stage13.py \
  --role fqe --task "$task" --seed "$seed" --repo "$repo" \
  --config-dir "$root/runs/stage130${tag}/configs" --output-root "$root" --profile full \
  --tag "$tag" --device cpu --threads 1 --wait-actor
