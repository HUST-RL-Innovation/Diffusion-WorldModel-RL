#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-11%2
#SBATCH --nodelist=hepnode1,hepnode3
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s135_cql_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s135_cql_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
hopper_data="$HOME/workspace/Diffusion-WorldModel-RL-stage13/runs/stage115_local_rank_20261212/hopper"
task="${TASK:?TASK required}"; split="${SPLIT:-dev}"; seed_base="${SEED_BASE:-84}"
seed=$((seed_base + SLURM_ARRAY_TASK_ID))
mode="${CQL_MODE:-margin}"; alpha="${CQL_ALPHA:?CQL_ALPHA required}"; tag="${TAG:?TAG required}"
case "${split}:${task}" in
  dev:hopper) actor="$root/checkpoints/stage130/iql_hopper_s${seed}.pt"; data="$hopper_data";;
  dev:walker) actor="$root/checkpoints/stage130/iql_walker_s${seed}.pt"; data="$root/data/stage104/walker2d";;
  dev:halfcheetah) actor="$root/checkpoints/stage130_hc/iql_halfcheetah_s${seed}.pt"; data="$root/data/stage130/halfcheetah_medium";;
  holdout:hopper) actor="$root/checkpoints/stage130_holdout/iql_hopper_s${seed}.pt"; data="$hopper_data";;
  *) echo "bad split/task: $split $task" >&2; exit 2;;
esac
outdir="$root/checkpoints/stage135_cql/${tag}"; mkdir -p "$outdir" 2>/dev/null || true
out="$outdir/fqe_${task}_s${seed}.pt"
if [ -e "$out" ]; then echo "skip existing $out"; exit 0; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "$actor" --data-dir "$data" --out "$out" \
  --steps 100000 --num-critics 5 --device cuda --threads 4 --log-every 5000 \
  --cql-alpha "$alpha" --cql-k 10 --cql-mode "$mode"
