#!/bin/bash
#SBATCH --job-name=stage5_holdout
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=stage5_holdout_%j.out
#SBATCH --error=stage5_holdout_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

PYTHON=/home/hlx/.local/miniconda/envs/rl_stage42/bin/python

echo "===== Holdout: Trust Region 1.0 ====="

"$PYTHON" -u scripts/stage5_evaluate.py \
  --config configs/stage5_holdout_trust_r100.yaml \
  --device cuda \
  --episodes 100 \
  --policies sac,diffusion_rl_ddpm,wm_diffusion_rl

echo "===== Holdout: Unrestricted K=4 ====="

"$PYTHON" -u scripts/stage5_evaluate.py \
  --config configs/stage5_holdout_unrestricted.yaml \
  --device cuda \
  --episodes 100 \
  --policies diffusion_rl_ddpm,wm_diffusion_rl

echo "===== Done ====="
