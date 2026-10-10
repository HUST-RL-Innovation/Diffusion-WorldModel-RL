#!/bin/bash
#SBATCH --job-name=stage5_rank_diag
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=stage5_rank_diag_%j.out
#SBATCH --error=stage5_rank_diag_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON=/home/hlx/.local/miniconda/envs/rl_stage42/bin/python
for mode in first q_only reward_only; do
    echo "===== score_mode=$mode ====="
    "$PYTHON" -u scripts/stage5_evaluate.py \
      --config "configs/stage5_rank_${mode}.yaml" \
      --device cuda --episodes 50 \
      --policies diffusion_rl_ddpm,wm_diffusion_rl
done
