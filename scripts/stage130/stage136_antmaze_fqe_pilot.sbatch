#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-7%4
#SBATCH --nodelist=hepnode1,hepnode3
#SBATCH --exclude=hepnode2
#SBATCH --requeue
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_antfqefix_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_antfqefix_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
steps="${FQE_STEPS:-15000}"
case "$SLURM_ARRAY_TASK_ID" in
  0) task=umaze; tag=plain; alpha=0.0;;
  1) task=medium_diverse; tag=plain; alpha=0.0;;
  2) task=umaze; tag=margin_a0.005; alpha=0.005;;
  3) task=medium_diverse; tag=margin_a0.005; alpha=0.005;;
  4) task=umaze; tag=margin_a0.01; alpha=0.01;;
  5) task=medium_diverse; tag=margin_a0.01; alpha=0.01;;
  6) task=umaze; tag=margin_a0.05; alpha=0.05;;
  7) task=medium_diverse; tag=margin_a0.05; alpha=0.05;;
  *) echo "bad array id" >&2; exit 2;;
esac
outdir="$root/checkpoints/stage136_antmaze/${tag}"; mkdir -p "$outdir"
out="$outdir/fqe_antmaze_${task}_s134.pt"
if [ -e "$out" ]; then echo "skip existing $out"; exit 0; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed 134 --actor-path "$root/checkpoints/stage135_antmaze/iql_antmaze_${task}_s134.pt" \
  --data-dir "$root/data/stage135/antmaze_${task}" --out "$out" \
  --steps "$steps" --num-critics 5 --device cuda --threads 4 --log-every 2500 \
  --reward-shift -1.0 --cql-alpha "$alpha" --cql-k 10 --cql-mode margin
