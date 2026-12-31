#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-71%72
#SBATCH --nodelist=hepnode0
#SBATCH --time=04:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_comp_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_comp_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
offset="${OFFSET:-0}"; idx=$((offset + SLURM_ARRAY_TASK_ID))
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/stage136_cql_complementarity.py \
  --repo "$repo" --root "$root" --out "$root/runs/stage136_cql_complementarity/raw" \
  --index "$idx" --arms "${ARMS:-B,F_H0,G4_H0,L_H0,F_H0_s5,A_H0_lcb2,L_H0_lcb2,TR16,RATSB2}" \
  ${EXTRA_ARGS:-}
