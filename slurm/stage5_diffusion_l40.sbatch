#!/usr/bin/env bash
#SBATCH --job-name=stage5_diffusion
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=stage5_diffusion_%j.out
#SBATCH --error=stage5_diffusion_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
"$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__,torch.cuda.get_device_name(0))'
"$PYTHON_BIN" -u scripts/stage5_train_diffusion.py --config configs/stage5_pendulum.yaml --device cuda --steps 4000
"$PYTHON_BIN" -u scripts/stage5_evaluate.py --config configs/stage5_pendulum.yaml --device cuda --episodes 50 --policies sac,diffusion_bc_ddpm,diffusion_rl_ddpm,wm_sac,wm_diffusion_bc,wm_diffusion_rl
"$PYTHON_BIN" -u scripts/stage5_plot.py --config configs/stage5_pendulum.yaml
