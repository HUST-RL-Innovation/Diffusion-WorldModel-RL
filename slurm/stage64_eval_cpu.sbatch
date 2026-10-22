#!/usr/bin/env bash
#SBATCH --job-name=stage64_eval
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-6%6
#SBATCH --output=logs/stage64_eval_%A_%a.out
#SBATCH --error=logs/stage64_eval_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TASKS=(pendulum pendulum_mass15 pendulum_length08 pendulum_gravity12 pendulum_noise005 pendulum_delay1 mountaincar)
TASK="${TASKS[${SLURM_ARRAY_TASK_ID:?}]}"
"${PYTHON_BIN}" -u scripts/stage64_evaluate.py \
  --tasks "${TASK}" \
  --policies random,zero,heuristic,mlp_bc,sac,diffusion_bc,diffusion_rl,planner \
  --seeds 43,44,45 --episodes 50 --device cpu
