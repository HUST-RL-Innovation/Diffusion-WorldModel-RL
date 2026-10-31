#!/usr/bin/env bash
#SBATCH --job-name=stage71_export
#SBATCH --partition=epic-cluster-compute-a100-01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --array=0-2%1
#SBATCH --output=/workspace/runs/EPIC-RL/zhoujiaqi/stage71/logs/%x-%A-%a.out
#SBATCH --error=/workspace/runs/EPIC-RL/zhoujiaqi/stage71/logs/%x-%A-%a.err
set -euo pipefail
cd /workspace/data/individual/zhoujiaqi/Diffusion-WorldModel-RL
PY=/workspace/envs/EPIC-RL/epic_rl/bin/python
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
mkdir -p runs/stage71/latents/quality_100
for split in train val test; do
  "$PY" -u scripts/stage65_export_latents.py \
    --checkpoint "checkpoints/stage65_v2/rssm_quality_100_s${seed}.pt" \
    --data "data/stage64/pendulum/quality_100/${split}.npz" \
    --out "runs/stage71/latents/quality_100/s${seed}_${split}_state.npz" \
    --device cuda
done
