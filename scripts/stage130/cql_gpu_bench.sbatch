#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:L40:1
#SBATCH --time=00:15:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s134_cql_bench.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s134_cql_bench.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"; rm -rf "$root/runs/stage134_cql_bench"
time "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py --repo "$PWD" --seed 84 --actor-path "$root/checkpoints/stage130/iql_hopper_s84.pt" --data-dir runs/stage115_local_rank_20261212/hopper --out "$root/runs/stage134_cql_bench/fqe.pt" --steps 200 --num-critics 5 --device cuda --threads 4 --log-every 100 --cql-alpha 1.0 --cql-k 10
