#!/usr/bin/env bash
#SBATCH --job-name=walker_fqe_train
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:35:00
#SBATCH --array=0-2%3
#SBATCH --output=fqe_train_%A_%a.out
#SBATCH --error=fqe_train_%A_%a.err
set -euo pipefail

repo="${1:?Pass the repository with the offline dataset and frozen policy}"
run_dir="${2:?Pass the checkpoint directory}"
steps="${3:-30000}"
seed=$((43 + ${SLURM_ARRAY_TASK_ID:?}))
threads="${SLURM_CPUS_PER_TASK:-2}"
code_dir="${STAGE113_CODE_DIR:-${SLURM_SUBMIT_DIR:?}}"
python_bin="${PYTHON_BIN:-$HOME/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

exec "$python_bin" -u "$code_dir/stage113_train_fqe.py" \
    --repo "$repo" --seed "$seed" --steps "$steps" --threads "$threads" \
    --out "$run_dir/fqe_iql_s${seed}.pt"
