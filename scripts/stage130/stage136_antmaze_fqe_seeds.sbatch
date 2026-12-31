#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-31%4
#SBATCH --nodelist=hepnode1,hepnode3
#SBATCH --exclude=hepnode2
#SBATCH --requeue
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_ant3bfqe_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_ant3bfqe_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
n="${N_SEEDS:-8}"; seed_start="${SEED_START:-135}"
if [ "$SLURM_ARRAY_TASK_ID" -lt "$((2*n))" ]; then role=plain; alpha=0.0; tag=plain; local=$SLURM_ARRAY_TASK_ID
else role=cql; alpha=0.005; tag=margin_a0.005; local=$((SLURM_ARRAY_TASK_ID - 2*n)); fi
if [ "$local" -lt "$n" ]; then task=umaze; seed=$((seed_start + local)); else task=medium_diverse; seed=$((seed_start + local - n)); fi
actor="$root/checkpoints/stage136_antmaze/iql/iql_antmaze_${task}_s${seed}.pt"
outdir="$root/checkpoints/stage136_antmaze/${tag}"; mkdir -p "$outdir"
out="$outdir/fqe_antmaze_${task}_s${seed}.pt"
if [ -e "$out" ]; then echo "skip existing $out"; exit 0; fi
if [ ! -e "$actor" ]; then echo "missing actor $actor" >&2; exit 2; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "$actor" --data-dir "$root/data/stage135/antmaze_${task}" \
  --out "$out" --steps 15000 --num-critics 5 --device cuda --threads 4 --log-every 2500 \
  --reward-shift -1.0 --cql-alpha "$alpha" --cql-k 10 --cql-mode margin
