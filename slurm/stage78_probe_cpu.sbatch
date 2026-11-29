#!/usr/bin/env bash
#SBATCH --job-name=stage78_probe
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage78_probe_%A_%a.out
#SBATCH --error=logs/stage78_probe_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
VARIANTS=(qstrong qonly imagine)
v=${VARIANTS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage75_train_latent_diffusion_rl.py \
  --config "configs/stage78_latent_${v}_s43.yaml" --device cpu
