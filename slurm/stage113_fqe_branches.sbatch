#!/usr/bin/env bash
#SBATCH --job-name=walker_fqe_branches
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --array=0-5%6
#SBATCH --output=fqe_branches_%A_%a.out
#SBATCH --error=fqe_branches_%A_%a.err
set -euo pipefail

repo="${1:?Pass the repository with frozen checkpoints}"
run_dir="${2:?Pass the Stage 11.3 output directory}"
archived="${3:?Pass the Stage 11.2 branch directory}"
code_dir="${STAGE113_CODE_DIR:-${SLURM_SUBMIT_DIR:?}}"
python_bin="${PYTHON_BIN:-$HOME/.local/miniconda/envs/rl_stage42/bin/python}"
task="${SLURM_ARRAY_TASK_ID:?}"
seed=$((43 + task % 3))
split=archived
source_dir="$archived"
if ((task >= 3)); then
    split=fresh
    source_dir="$run_dir/fresh"
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

exec "$python_bin" -u "$code_dir/stage113_eval_fqe.py" \
    --repo "$repo" --seed "$seed" --checkpoint "$run_dir/fqe_iql_s${seed}.pt" \
    --split "$split" --out "$run_dir/branch_${split}_s${seed}.csv" \
    "$source_dir"/probe_s"${seed}"_r*.csv
