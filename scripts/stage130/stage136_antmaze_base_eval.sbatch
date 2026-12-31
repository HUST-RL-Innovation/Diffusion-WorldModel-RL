#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-15%8
#SBATCH --exclude=hepnode2
#SBATCH --requeue
#SBATCH --time=00:45:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_ant3bbase_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_ant3bbase_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
n="${N_SEEDS:-8}"; seed_start="${SEED_START:-135}"
if [ "$SLURM_ARRAY_TASK_ID" -lt "$n" ]; then task=umaze; seed=$((seed_start + SLURM_ARRAY_TASK_ID)); else task=medium_diverse; seed=$((seed_start + SLURM_ARRAY_TASK_ID - n)); fi
actor="$root/checkpoints/stage136_antmaze/iql/iql_antmaze_${task}_s${seed}.pt"
out="$root/runs/stage136_antmaze/base_eval/eval_${task}_s${seed}.json"
mkdir -p "$(dirname "$out")"
if [ -e "$out" ]; then echo "skip existing $out"; exit 0; fi
if [ ! -e "$actor" ]; then echo "missing actor $actor" >&2; exit 2; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/antmaze_eval.py \
  --repo "$repo" --actor-path "$actor" --seed "$seed" --task "$task" --policy iql \
  --out "$out" --n-resets 64
