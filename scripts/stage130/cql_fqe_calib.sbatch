#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-6%2
#SBATCH --nodelist=hepnode1,hepnode3
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s135_cql_calib_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s135_cql_calib_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"
case "$id" in
  0) mode=margin; alpha=0.01;  tag=margin_a0.01;;
  1) mode=margin; alpha=0.05;  tag=margin_a0.05;;
  2) mode=margin; alpha=0.2;   tag=margin_a0.2;;
  3) mode=margin; alpha=1.0;   tag=margin_a1.0;;
  4) mode=cql_h;  alpha=0.005; tag=cqlh_a0.005;;
  5) mode=cql_h;  alpha=0.02;  tag=cqlh_a0.02;;
  6) mode=cql_h;  alpha=0.1;   tag=cqlh_a0.1;;
esac
outdir="$root/checkpoints/stage135_cql_calib/${tag}"; mkdir -p "$outdir" 2>/dev/null || true
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed 84 --actor-path "$root/checkpoints/stage130/iql_hopper_s84.pt" \
  --data-dir "$HOME/workspace/Diffusion-WorldModel-RL-stage13/runs/stage115_local_rank_20261212/hopper" \
  --out "$outdir/fqe_hopper_s84.pt" \
  --steps 30000 --num-critics 5 --device cuda --threads 4 --log-every 5000 \
  --cql-alpha "$alpha" --cql-k 10 --cql-mode "$mode"
