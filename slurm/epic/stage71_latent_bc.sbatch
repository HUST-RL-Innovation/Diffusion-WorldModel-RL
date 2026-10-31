#!/usr/bin/env bash
#SBATCH --job-name=stage71_latent_bc
#SBATCH --partition=epic-cluster-compute-a100-01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-2%1
#SBATCH --output=/workspace/runs/EPIC-RL/zhoujiaqi/stage71/logs/%x-%A-%a.out
#SBATCH --error=/workspace/runs/EPIC-RL/zhoujiaqi/stage71/logs/%x-%A-%a.err
set -euo pipefail
cd /workspace/data/individual/zhoujiaqi/Diffusion-WorldModel-RL
PY=/workspace/envs/EPIC-RL/epic_rl/bin/python
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"$PY" -u scripts/stage67_latent_bc.py \
  --train-latents "runs/stage71/latents/quality_100/s${seed}_train_state.npz" \
  --val-latents "runs/stage71/latents/quality_100/s${seed}_val_state.npz" \
  --test-latents "runs/stage71/latents/quality_100/s${seed}_test_state.npz" \
  --out "checkpoints/stage71/latent_bc_val_s${seed}.pt" \
  --seed "$seed" --steps 8000 --device cuda
