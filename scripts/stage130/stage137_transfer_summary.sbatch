#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --nodelist=hepnode0
#SBATCH --nice=10000
#SBATCH --time=00:10:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage137_transfer/logs/summary_%j.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage137_transfer/logs/summary_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$SLURM_SUBMIT_DIR"
root="$HOME/workspace/Diffusion-WorldModel-RL/runs"
sha256sum -c STAGE137_LOCK.sha256
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/stage137_transfer_summary.py \
     --raw "$root/stage137_transfer/raw" --ref "$root/stage136_antmaze/probes_3b/raw" \
     --out "$root/stage137_transfer/summary"
