#!/usr/bin/env bash
#SBATCH --job-name=stage67_bc
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --array=0-5%6
#SBATCH --output=logs/stage67_bc_%A_%a.out
#SBATCH --error=logs/stage67_bc_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SEEDS=(43 44 45)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
if [ "$((idx / 3))" -eq 0 ]; then
  kind=mlp_bc
  script=scripts/train_mlp_bc.py
else
  kind=diffusion
  script=scripts/train_policy.py
fi
"${PYTHON_BIN}" -u "${script}" --config "configs/stage67_mountaincar_${kind}_s${seed}.yaml" --device cpu
