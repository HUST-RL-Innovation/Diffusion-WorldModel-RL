#!/usr/bin/env bash
#SBATCH --job-name=stage66_dev
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-5%6
#SBATCH --output=logs/stage66_dev_%A_%a.out
#SBATCH --error=logs/stage66_dev_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TASKS=(pendulum pendulum_mass15 pendulum_length08 pendulum_gravity12 pendulum_noise005 pendulum_delay1)
TASK="${TASKS[${SLURM_ARRAY_TASK_ID:?}]}"
"${PYTHON_BIN}" -u scripts/stage66_safe_planner.py \
  --tasks "${TASK}" --seeds 43 --episodes 50 --seed-start 121000 \
  --thresholds 0.0005,0.001,0.002,0.003,0.005,0.01 \
  --device cpu --out-root runs/stage66/dev
