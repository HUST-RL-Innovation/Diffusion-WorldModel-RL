#!/usr/bin/env bash
#SBATCH --job-name=stage67_dq_eval
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --array=0-5%6
#SBATCH --output=logs/stage67_dq_eval_%A_%a.out
#SBATCH --error=logs/stage67_dq_eval_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
QUALITIES=(quality_050 quality_025)
SEEDS=(43 44 45)
idx=${SLURM_ARRAY_TASK_ID:?}
q=${QUALITIES[$((idx / 3))]}
s=${SEEDS[$((idx % 3))]}
"${PYTHON_BIN}" -u scripts/stage5_evaluate.py \
  --config "configs/stage67_policy_${q}_s${s}.yaml" --device cpu \
  --episodes 100 --policies sac,diffusion_bc_ddpm,diffusion_rl_ddpm,wm_diffusion_rl
