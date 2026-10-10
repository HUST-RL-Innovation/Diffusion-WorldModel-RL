#!/bin/bash
#SBATCH --job-name=stage5_plan_ablation
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=stage5_plan_%j.out
#SBATCH --error=stage5_plan_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

PYTHON=/home/hlx/.local/miniconda/envs/rl_stage42/bin/python

for k in 1 4; do
    echo "===== Evaluating K=$k ====="

    "$PYTHON" -u scripts/stage5_evaluate.py \
      --config configs/stage5_planner_k${k}.yaml \
      --device cuda \
      --episodes 50 \
      --policies diffusion_rl_ddpm,wm_diffusion_rl
done
