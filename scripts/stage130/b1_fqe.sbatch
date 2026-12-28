#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-11%4
#SBATCH --time=02:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s132_b1_%A_%a.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/s132_b1_%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
id="$SLURM_ARRAY_TASK_ID"
if [ "$id" -lt 6 ]; then tag=_12k; models="$root/checkpoints/stage130_12k_eval"; seed=$((84+id)); else tag=""; models="$root/checkpoints/stage130"; seed=$((84+id-6)); fi
group="${B1_GROUP:-indep}"
outdir="$root/checkpoints/stage132_b1_${group}"
mkdir -p "$outdir"
extra=(--independent-target --independent-batch)
if [ "$group" = "rpf" ]; then extra+=(--rpf --prior-scale 0.1); fi
if [ -n "${OUT_SUFFIX:-}" ]; then out="$outdir/fqe_hopper_s${seed}${tag}${OUT_SUFFIX}.pt"; else out="$outdir/fqe_hopper_s${seed}${tag}.pt"; fi
cd "$repo"
exec "$HOME/.local/miniconda/envs/rl_stage42/bin/python" -u scripts/stage130/train_fqe_ensemble.py \
  --repo "$repo" --seed "$seed" --actor-path "$models/iql_hopper_s${seed}.pt" \
  --data-dir runs/stage115_local_rank_20261212/hopper --out "$out" \
  --steps "${STEPS:-100000}" --num-critics 5 --device cpu --threads 4 --log-every "${LOG_EVERY:-5000}" \
  "${extra[@]}"
