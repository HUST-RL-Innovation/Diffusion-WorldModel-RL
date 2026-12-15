#!/usr/bin/env bash
#SBATCH --job-name=local_rank
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:35:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
repo="${1:?repository}"
run="${2:?isolated run directory}"
mode="${3:?prepare, fit, smoke, or evaluate}"
task="${4:-hopper}"
index="${SLURM_ARRAY_TASK_ID:-0}"
python_bin="${PYTHON_BIN:-$HOME/.local/miniconda/envs/rl_stage42/bin/python}"
code="${STAGE115_CODE_DIR:-$repo/scripts/stage115}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$repo"
case "$mode" in
    prepare)
        export MINARI_DATASETS_PATH="$run/minari"
        exec "$python_bin" -u scripts/stage104_prepare_walker2d.py \
            --dataset mujoco/hopper/medium-v0 --out-dir "$run/hopper"
        ;;
    fit)
        exec "$python_bin" -u "$code/stage115_fit.py" --repo "$repo" --run "$run" --task "$task" --index "$index"
        ;;
    smoke|evaluate)
        exec "$python_bin" -u "$code/stage115_eval.py" --repo "$repo" --run "$run" \
            --task "$task" --index "$index" --mode "$mode"
        ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
