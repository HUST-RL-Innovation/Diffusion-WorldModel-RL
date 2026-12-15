#!/usr/bin/env bash
#SBATCH --job-name=walker_local
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:18:00
#SBATCH --array=0-35%12
#SBATCH --output=confirm_%A_%a.out
#SBATCH --error=confirm_%A_%a.err
set -euo pipefail
repo="${1:?repository}"
out="${2:?output directory}"
fqe="${3:?folder with stage113 FQE checkpoints}"
first="${4:-270000}"
episodes="${5:-24}"
code="${STAGE114_CODE_DIR:-$repo/scripts}"
python_bin="${PYTHON_BIN:-$HOME/.local/miniconda/envs/rl_stage42/bin/python}"
task="${SLURM_ARRAY_TASK_ID:?}"
seed=$((43 + task / 12))
reset=$((first + episodes * (task % 12)))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -u "$code/stage114_confirm.py" --repo "$repo" --seed "$seed" --out "$out" \
    --checkpoint-dir "$fqe" --reset-start "$reset" --episodes "$episodes"
