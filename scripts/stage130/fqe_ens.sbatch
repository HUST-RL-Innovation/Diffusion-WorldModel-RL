#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-23%6
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/fqe_ens_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/fqe_ens_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"
if [ "$id" -lt 12 ]; then tag=_12k; ens=stage130_ens_12k; i=$id; else tag=""; ens=stage130_ens_200k; i=$((id-12)); fi
if [ "$i" -lt 6 ]; then task=walker; seed=$((84+i)); data=data/stage104/walker2d; else task=hopper; seed=$((84+i-6)); data=runs/stage115_local_rank_20261212/hopper; fi
mkdir -p "$root/checkpoints/$ens"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "$root/checkpoints/stage130${tag}/iql_${task}_s${seed}.pt" \
  --data-dir "$data" --out "$root/checkpoints/$ens/fqe_${task}_s${seed}.pt" \
  --steps 100000 --num-critics 5 --device cuda --threads 1 --log-every 5000
