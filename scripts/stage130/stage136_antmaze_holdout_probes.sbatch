#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --array=0-63%64
#SBATCH --exclude=hepnode2
#SBATCH --requeue
#SBATCH --time=03:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_ant3b_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s136_ant3b_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage135"; root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/stage136_antmaze_holdout_eval.py \
  --repo "$repo" --root "$root" --out "${PROBE_OUT:-$root/runs/stage136_antmaze/probes_3b/raw}" \
  --index "$SLURM_ARRAY_TASK_ID" --protocol "${PROTOCOL:?PROTOCOL required}" \
  --start-mode "${START_MODE:-early}" --tasks "${TASKS:-umaze,medium_diverse}" \
  --seed-start "${SEED_START:-135}" --n-seeds "${N_SEEDS:-8}" \
  --resets-per-part "${RESETS_PER_PART:-16}" --cql-tag "${CQL_TAG:-margin_a0.005}" \
  --arms "${ARMS:-}" --diff-path "${DIFF_PATH:-}" ${EXTRA_ARGS:-}
