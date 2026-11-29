#!/usr/bin/env bash
#SBATCH --job-name=stage72_ld_q8
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=logs/stage72_ld_q8_%A_%a.out
#SBATCH --error=logs/stage72_ld_q8_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SEEDS=(43 44 45)
seed=${SEEDS[${SLURM_ARRAY_TASK_ID:?}]}
"${PYTHON_BIN}" -u scripts/stage72_eval_latent_diffusion.py \
  --seeds "$seed" --episodes 100 --device cpu --q-filter 8 \
  --policy "checkpoints/stage72/latent_diffusion_s{seed}.pt" \
  --policy-name latent_diffusion_q8 \
  --out-root runs/stage72/latent_diffusion_q8_eval
