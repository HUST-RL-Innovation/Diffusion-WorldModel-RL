#!/usr/bin/env bash
#SBATCH --job-name=walker_score_loop
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:35:00
#SBATCH --array=0-11%12
#SBATCH --output=loop_%A_%a.out
#SBATCH --error=loop_%A_%a.err
set -euo pipefail

repo="${1:?Pass the repository containing the frozen checkpoints}"
run_dir="${2:?Pass the output directory}"
first_reset="${3:?Pass the first reset seed}"
episodes="${4:?Pass episodes per job}"
shift 4
task="${SLURM_ARRAY_TASK_ID:?}"
seed=$((43 + task / 4))
chunk=$((task % 4))
reset_start=$((first_reset + episodes * chunk))
script_dir="${STAGE112_CODE_DIR:-$run_dir}"
python_bin="${PYTHON_BIN:-$HOME/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

exec "$python_bin" -u "$script_dir/stage112_walker_closed_loop.py" \
    --repo "$repo" --seed "$seed" --reset-start "$reset_start" --episodes "$episodes" \
    --out "$run_dir/loop_s${seed}_r${reset_start}.csv" "$@"
