#!/usr/bin/env bash
#SBATCH --job-name=stage98_lunar_diff_trust
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --array=0-11%3
#SBATCH --output=logs/stage98_lunar_diff_trust_%A_%a.out
#SBATCH --error=logs/stage98_lunar_diff_trust_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
SEEDS=(43 44 45)
KS=(4 32)
TRUSTS=(none 0.25)
idx=${SLURM_ARRAY_TASK_ID:?}
seed=${SEEDS[$((idx % 3))]}
k=${KS[$(((idx / 3) % 2))]}
trust=${TRUSTS[$(((idx / 6) % 2))]}
"${PYTHON_BIN}" -u scripts/stage75_eval_lunar_planner.py \
  --seeds "$seed" --episodes 50 --device cpu \
  --candidates "$k" --horizon 4 --trust "$trust" \
  --policies planner_diffusion \
  --out-root "runs/stage98/lunar_diffusion_trust/trust${trust}_K${k}"
