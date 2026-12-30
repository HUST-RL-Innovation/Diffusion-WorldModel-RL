#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-11%6
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s134_cql_wh_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s134_cql_wh_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"
if [ "$id" -lt 6 ]; then task=walker; seed=$((84+id)); data=data/stage104/walker2d; actor_root="$root/checkpoints/stage130"; else task=halfcheetah; seed=$((84+id-6)); data=data/stage130/halfcheetah_medium; actor_root="$root/checkpoints/stage130_hc"; fi
outdir="$root/checkpoints/stage134_cql/alpha01"; mkdir -p "$outdir" 2>/dev/null || true
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "${actor_root}/iql_${task}_s${seed}.pt" \
  --data-dir "$data" --out "$outdir/fqe_${task}_s${seed}.pt" \
  --steps 100000 --num-critics 5 --device cuda --threads 4 --log-every 5000 \
  --cql-alpha 0.1 --cql-k 10
