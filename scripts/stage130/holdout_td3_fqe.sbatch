#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-23%4
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s132_td3_fqe_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s132_td3_fqe_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"
if [ "$id" -lt 12 ]; then task=walker; seed=$((96+id)); data=data/stage104/walker2d; else task=hopper; seed=$((96+id-12)); data=runs/stage115_local_rank_20261212/hopper; fi
actor="$root/checkpoints/stage132_holdout_td3/td3bc_${task}_s${seed}.pt"
while [ ! -f "$actor" ]; do sleep 20; done
outdir="$root/checkpoints/stage132_holdout_td3_ens"; mkdir -p "$outdir"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "$actor" --data-dir "$data" --policy td3bc \
  --out "$outdir/fqe_${task}_s${seed}.pt" \
  --steps 100000 --num-critics 5 --device cpu --threads 4 --log-every 5000
