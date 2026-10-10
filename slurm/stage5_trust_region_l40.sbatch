#!/bin/bash
#SBATCH --job-name=stage5_trust
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=stage5_trust_%j.out
#SBATCH --error=stage5_trust_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON="/home/hlx/.local/miniconda/envs/rl_stage42/bin/python"
for tag in r025 r050 r100; do
  echo "===== world_full trust_radius=${tag} ====="
  "$PYTHON" -u scripts/stage5_evaluate.py \
    --config "configs/stage5_trust_k4_${tag}.yaml" \
    --device cuda --episodes 50 \
    --policies diffusion_rl_ddpm,wm_diffusion_rl
done
