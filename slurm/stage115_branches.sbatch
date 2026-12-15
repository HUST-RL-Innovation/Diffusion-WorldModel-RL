#!/usr/bin/env bash
#SBATCH --job-name=rank_branch
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
repo="${1:?repository}"
run="${2:?run directory}"
mode="${3:?smoke or evaluate}"
task="${4:?walker or hopper}"
code="${STAGE115_CODE_DIR:-$repo/scripts/stage115}"
python_bin="${PYTHON_BIN:-$HOME/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -u "$code/stage115_branches.py" --repo "$repo" --run "$run" \
    --task "$task" --index "${SLURM_ARRAY_TASK_ID:?}" --mode "$mode"
