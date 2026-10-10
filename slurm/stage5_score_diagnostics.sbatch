#!/bin/bash
#SBATCH --job-name=stage5_score_diag
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=stage5_score_diag_%j.out
#SBATCH --error=stage5_score_diag_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

PYTHON=/home/hlx/.local/miniconda/envs/rl_stage42/bin/python

for name in k4_h1_u1 k4_h2_u0 k4_h1_u0; do
    echo "===== $name ====="

    "$PYTHON" -u scripts/stage5_evaluate.py \
        --config configs/stage5_${name}.yaml \
        --device cuda \
        --episodes 50 \
        --policies diffusion_rl_ddpm,wm_diffusion_rl
done
