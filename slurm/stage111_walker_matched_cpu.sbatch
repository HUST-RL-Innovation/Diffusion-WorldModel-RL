#!/usr/bin/env bash
#SBATCH --job-name=walker_matched
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --array=0-2%3
#SBATCH --output=walker_matched_%A_%a.out
#SBATCH --error=walker_matched_%A_%a.err
set -euo pipefail
repo="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
out_dir="${1:-$repo/runs/stage111_${SLURM_ARRAY_JOB_ID:?}}"
limit="${2:-18}"
python_bin="${PYTHON_BIN:-python}"
seeds=(43 44 45)
seed="${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -u "$repo/scripts/stage111_walker_matched_continuation.py" \
    --repo "$repo" --seed "$seed" --limit-per-group "$limit" \
    --archived "$repo/runs/stage105/walker_audit_s$seed.csv" \
    --out "$out_dir/walker_matched_s$seed.csv"
