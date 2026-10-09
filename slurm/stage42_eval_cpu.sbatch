#!/usr/bin/env bash
#SBATCH --job-name=stage42_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=10:00:00
#SBATCH --output=stage42_eval_%j.out
#SBATCH --error=stage42_eval_%j.err

set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from project root}}"
: "${PYTHON_BIN:?Please submit using bash slurm/stage42_submit.sh after activating a Python environment}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg

"$PYTHON_BIN" slurm/stage42_prepare.py check \
  --manifest runs/stage42_slurm/manifest.json

"$PYTHON_BIN" scripts/evaluate_stage41.py \
  --manifest runs/stage42_slurm/manifest.json \
  --episodes 50 \
  --steps 0,100,250,500,1000,2000,4000,6000,8000,10000 \
  --device cpu \
  --output-root runs/stage42_slurm/evaluation

"$PYTHON_BIN" scripts/plot_stage41.py \
  --csv runs/stage42_slurm/evaluation/aggregate_curves.csv \
  --output runs/stage42_slurm/evaluation/return_curves.png
printf 'Stage4.2 evaluation completed: runs/stage42_slurm/evaluation\n'
