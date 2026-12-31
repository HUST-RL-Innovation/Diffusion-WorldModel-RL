#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40:1
#SBATCH --array=0-15%4
#SBATCH --nodelist=hepnode1,hepnode3
#SBATCH --exclude=hepnode2
#SBATCH --requeue
#SBATCH --time=01:30:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_ant3bddpm_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_ant3bddpm_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
n="${N_SEEDS:-8}"; seed_start="${SEED_START:-135}"
if [ "$SLURM_ARRAY_TASK_ID" -lt "$n" ]; then
  task=umaze; seed=$((seed_start + SLURM_ARRAY_TASK_ID))
else
  task=medium_diverse; seed=$((seed_start + SLURM_ARRAY_TASK_ID - n))
fi
out="$root/checkpoints/stage136_antmaze/diff/diff_antmaze_${task}_s${seed}.pt"
mkdir -p "$(dirname "$out")"
if [ -e "$out" ]; then echo "skip existing $out"; exit 0; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/train_policy.py \
  --config "$root/runs/stage136_antmaze/configs/diff_antmaze_${task}_s${seed}.yaml" \
  --device cuda --steps 50000 --run-name "stage136_diff_antmaze_${task}_s${seed}"
