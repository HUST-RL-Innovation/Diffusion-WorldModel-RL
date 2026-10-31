#!/usr/bin/env bash
#SBATCH --job-name=stage71_dreamer
#SBATCH --partition=epic-cluster-compute-a100-01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-5%1
#SBATCH --output=/workspace/runs/EPIC-RL/zhoujiaqi/stage71/logs/%x-%A-%a.out
#SBATCH --error=/workspace/runs/EPIC-RL/zhoujiaqi/stage71/logs/%x-%A-%a.err
set -euo pipefail
cd /workspace/data/individual/zhoujiaqi/Diffusion-WorldModel-RL
PY=/workspace/envs/EPIC-RL/epic_rl/bin/python
SEEDS=(43 44 45)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
if [ "$((idx / 3))" -eq 0 ]; then kind=bc; else kind=nobc; fi
"$PY" -u scripts/stage68_train_dreamer.py \
  --config "configs/stage71_dreamer_${kind}_s${seed}.yaml" --device cuda
