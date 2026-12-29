#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-11%4
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s132_hc_fqe_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s132_hc_fqe_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
seed=$((96+SLURM_ARRAY_TASK_ID))
outdir="$root/checkpoints/stage132_holdout_hc_ens"; mkdir -p "$outdir"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "$root/checkpoints/stage132_holdout_hc/iql_halfcheetah_s${seed}.pt" \
  --data-dir data/stage130/halfcheetah_medium --out "$outdir/fqe_halfcheetah_s${seed}.pt" \
  --steps 100000 --num-critics 5 --device cpu --threads 4 --log-every 5000
