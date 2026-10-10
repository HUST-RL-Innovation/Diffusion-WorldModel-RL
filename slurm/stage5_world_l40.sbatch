#!/usr/bin/env bash
#SBATCH --job-name=stage5_world
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=stage5_world_%j.out
#SBATCH --error=stage5_world_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
"$PYTHON_BIN" -c 'import torch, gymnasium, yaml; assert torch.cuda.is_available(), "CUDA unavailable"; print("torch",torch.__version__,"GPU",torch.cuda.get_device_name(0))'
"$PYTHON_BIN" -u scripts/stage5_train_model.py --config configs/stage5_pendulum.yaml --device cuda --steps 6000
"$PYTHON_BIN" -u scripts/stage5_diagnostics.py --config configs/stage5_pendulum.yaml --device cuda
