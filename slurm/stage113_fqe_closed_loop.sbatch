#!/usr/bin/env bash
#SBATCH --job-name=walker_fqe_loop
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:25:00
#SBATCH --array=0-11%12
#SBATCH --output=fqe_loop_%A_%a.out
#SBATCH --error=fqe_loop_%A_%a.err
set -euo pipefail

repo="${1:?Pass the repository with frozen checkpoints}"
run_dir="${2:?Pass the episode output directory}"
checkpoint_dir="${3:?Pass the FQE checkpoint directory}"
first_reset="${4:-240000}"
episodes="${5:-4}"
shift 5
code_dir="${STAGE113_CODE_DIR:-${SLURM_SUBMIT_DIR:?}}"
python_bin="${PYTHON_BIN:-$HOME/.local/miniconda/envs/rl_stage42/bin/python}"
task="${SLURM_ARRAY_TASK_ID:?}"
seed=$((43 + task / 4))
chunk=$((task % 4))
reset=$((first_reset + episodes * chunk))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

exec "$python_bin" -u "$code_dir/stage113_closed_loop.py" \
    --repo "$repo" --seed "$seed" --fqe-checkpoint "$checkpoint_dir/fqe_iql_s${seed}.pt" \
    --reset-start "$reset" --episodes "$episodes" --out "$run_dir/loop_s${seed}_r${reset}.csv" "$@"
