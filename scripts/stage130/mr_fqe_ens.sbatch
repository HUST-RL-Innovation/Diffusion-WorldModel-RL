#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-11%12
#SBATCH --time=01:30:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/mr_fqe_ens_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/mr_fqe_ens_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"
if [ "$id" -lt 6 ]; then task=walker; seed=$((84+id)); data=data/stage130/walker_medium_replay; else task=hopper; seed=$((84+id-6)); data=data/stage130/hopper_medium_replay; fi
actor="$root/checkpoints/stage130_mr/iql_${task}_s${seed}.pt"
while [ ! -f "$actor" ]; do sleep 20; done
mkdir -p "$root/checkpoints/stage130_ens_mr"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "$actor" --data-dir "$data" \
  --out "$root/checkpoints/stage130_ens_mr/fqe_${task}_s${seed}.pt" \
  --steps 100000 --num-critics 5 --device cpu --threads 4 --log-every 5000
