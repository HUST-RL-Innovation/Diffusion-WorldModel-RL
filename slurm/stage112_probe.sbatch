#!/usr/bin/env bash
#SBATCH --job-name=walker_score_probe
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:25:00
#SBATCH --array=0-11%12
#SBATCH --output=probe_%A_%a.out
#SBATCH --error=probe_%A_%a.err
set -euo pipefail

repo="${1:?Pass the repository containing the frozen checkpoints}"
run_dir="${2:-${SLURM_SUBMIT_DIR:?}}"
first_reset="${3:-210000}"
episodes="${4:-5}"
task="${SLURM_ARRAY_TASK_ID:?}"
seed=$((43 + task / 4))
chunk=$((task % 4))
reset_start=$((first_reset + episodes * chunk))
script_dir="${STAGE112_CODE_DIR:-$run_dir}"
python_bin="${PYTHON_BIN:-$HOME/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

exec "$python_bin" -u "$script_dir/stage112_walker_score_probe.py" \
    --repo "$repo" --seed "$seed" --reset-start "$reset_start" --episodes "$episodes" \
    --out "$run_dir/probe_s${seed}_r${reset_start}.csv"
