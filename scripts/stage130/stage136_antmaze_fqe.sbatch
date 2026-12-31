#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-3%2
#SBATCH --nodelist=hepnode1,hepnode3
#SBATCH --exclude=hepnode2
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_antfqe_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_antfqe_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
case "$SLURM_ARRAY_TASK_ID" in
  0) task=umaze; mode=plain; alpha=0.0;;
  1) task=medium_diverse; mode=plain; alpha=0.0;;
  2) task=umaze; mode=cql; alpha=0.01;;
  3) task=medium_diverse; mode=cql; alpha=0.01;;
  *) echo "bad array id" >&2; exit 2;;
esac
if [ "$mode" = "plain" ]; then outdir="$root/checkpoints/stage136_antmaze/plain"; else outdir="$root/checkpoints/stage136_antmaze/margin_a0.01"; fi
out="$outdir/fqe_antmaze_${task}_s134.pt"
mkdir -p "$outdir"
if [ -e "$out" ]; then echo "skip existing $out"; exit 0; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed 134 --actor-path "$root/checkpoints/stage135_antmaze/iql_antmaze_${task}_s134.pt" \
  --data-dir "$root/data/stage135/antmaze_${task}" --out "$out" \
  --steps 100000 --num-critics 5 --device cuda --threads 4 --log-every 5000 \
  --reward-shift -1.0 --cql-alpha "$alpha" --cql-k 10 --cql-mode margin
