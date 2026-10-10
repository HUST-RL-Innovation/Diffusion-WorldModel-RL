#!/usr/bin/env bash
#SBATCH --job-name=stage5_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=20:00:00
#SBATCH --output=stage5_%j.out
#SBATCH --error=stage5_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Must submit from repository root}"
: "${PYTHON_BIN:?Set PYTHON_BIN to an absolute python path before sbatch}"
"${PYTHON_BIN}" -c 'import torch, yaml; print("torch",torch.__version__)'
"${PYTHON_BIN}" scripts/stage5_run.py --config configs/stage5_pendulum.yaml --device cpu
