#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-23%4
#SBATCH --nodelist=hepnode1,hepnode3
#SBATCH --exclude=hepnode2
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_hocql_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_hocql_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
if [ "$SLURM_ARRAY_TASK_ID" -lt 12 ]; then
  task=walker; seed=$((96 + SLURM_ARRAY_TASK_ID))
  actor="$root/checkpoints/stage130_holdout/iql_walker_s${seed}.pt"; data="$root/data/stage104/walker2d"
else
  task=halfcheetah; seed=$((96 + SLURM_ARRAY_TASK_ID - 12))
  actor="$root/checkpoints/stage132_holdout_hc/iql_halfcheetah_s${seed}.pt"; data="$root/data/stage130/halfcheetah_medium"
fi
outdir="$root/checkpoints/stage136_cql/margin_a0.01"; mkdir -p "$outdir"
out="$outdir/fqe_${task}_s${seed}.pt"
if [ -e "$out" ]; then echo "skip existing $out"; exit 0; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "$actor" --data-dir "$data" --out "$out" \
  --steps 100000 --num-critics 5 --device cuda --threads 4 --log-every 5000 \
  --cql-alpha 0.01 --cql-k 10 --cql-mode margin
