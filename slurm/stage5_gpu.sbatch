#!/usr/bin/env bash
#SBATCH --job-name=stage5_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=stage5_gpu_%j.out
#SBATCH --error=stage5_gpu_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Must submit from repository root}"
: "${PYTHON_BIN:?Set PYTHON_BIN to absolute python path before sbatch}"
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__,torch.cuda.get_device_name(0))'
"${PYTHON_BIN}" scripts/stage5_run.py --config configs/stage5_pendulum.yaml --device cuda
