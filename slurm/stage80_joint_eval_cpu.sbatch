#!/usr/bin/env bash
#SBATCH --job-name=stage80_joint_eval
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage80_joint_eval_%A_%a.out
#SBATCH --error=logs/stage80_joint_eval_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage72_eval_latent_diffusion.py \
  --seeds "$seed" --episodes 100 --device cpu \
  --rssm "checkpoints/stage80/joint_world_s{seed}.pt" \
  --policy "checkpoints/stage80/joint_policy_s{seed}.pt" \
  --policy-name joint_rssm_diffusion \
  --out-root runs/stage80/joint_eval
