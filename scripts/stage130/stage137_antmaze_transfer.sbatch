#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --exclude=hepnode2
#SBATCH --array=0-127%4
#SBATCH --nodelist=hepnode0
#SBATCH --nice=10000
#SBATCH --time=00:50:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage137_transfer/logs/%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage137_transfer/logs/%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$SLURM_SUBMIT_DIR"
sha256sum -c STAGE137_LOCK.sha256
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/stage137_antmaze_transfer.py \
  --root "$root" --out "$root/runs/stage137_transfer" --index "$SLURM_ARRAY_TASK_ID" "$@"
