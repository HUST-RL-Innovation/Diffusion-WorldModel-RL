#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-5%2
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s134_cql_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s134_cql_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"
case $((id/2)) in 0) alpha=0.1; tag=01;; 1) alpha=1.0; tag=1;; 2) alpha=5.0; tag=5;; esac
seed=$((84+id%2)); outdir="$root/checkpoints/stage134_cql/alpha${tag}"; mkdir -p "$outdir" 2>/dev/null || true
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "$root/checkpoints/stage130/iql_hopper_s${seed}.pt" \
  --data-dir runs/stage115_local_rank_20261212/hopper --out "$outdir/fqe_hopper_s${seed}.pt" \
  --steps 100000 --num-critics 5 --device cuda --threads 4 --log-every 5000 \
  --cql-alpha "$alpha" --cql-k 10
