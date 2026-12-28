#!/bin/bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=00:40:00
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
root="$HOME/workspace/Diffusion-WorldModel-RL"
here="${SLURM_SUBMIT_DIR:?}"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u "$here/dose_matched.py" --repo "$repo" --root "$root" --out "$here/raw" --index "$SLURM_ARRAY_TASK_ID"
