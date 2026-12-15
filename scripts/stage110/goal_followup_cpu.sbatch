#!/usr/bin/env bash
#SBATCH --job-name=goal_followup
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:40:00
#SBATCH --output=slurm-%A_%a.log
set -euo pipefail

job_dir="${SLURM_SUBMIT_DIR:?Submit from the deployed experiment directory}"
repo="$(cd "$job_dir/../.." && pwd)"
python_bin="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mode="${1:-full}"

if [[ "$mode" == smoke ]]; then
    exec "$python_bin" -u "$job_dir/audit_goal_candidates.py" --repo "$repo" \
        --output "$job_dir/smoke" --steps 16 --batch 64 --episodes 2 --audit-episodes 1 --length 8
fi

if [[ "$mode" != full ]]; then
    echo "Expected smoke or full, got $mode" >&2
    exit 2
fi
seed="$((43 + ${SLURM_ARRAY_TASK_ID:?Submit full with --array=0-2}))"
exec "$python_bin" -u "$job_dir/audit_goal_candidates.py" --repo "$repo" \
    --output "$job_dir/s$seed" --seed "$seed" --steps 2000 --episodes 30 --audit-episodes 10
