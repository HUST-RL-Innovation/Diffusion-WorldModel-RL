#!/usr/bin/env bash
#SBATCH --job-name=stage65v2_eval
#SBATCH --partition=hepnodes
#SBATCH --nodelist=hepnode0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --array=0-8%4
#SBATCH --output=logs/stage65v2_eval_%A_%a.out
#SBATCH --error=logs/stage65v2_eval_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
QUALITIES=(quality_100 quality_050 quality_025)
SEEDS=(43 44 45)
idx=${SLURM_ARRAY_TASK_ID:?}
q=${QUALITIES[$((idx / 3))]}
s=${SEEDS[$((idx % 3))]}
EXTRA=()
if [ "$q" = "quality_100" ]; then
  EXTRA=(--ensemble "checkpoints/stage5/replicas/${s}/world_ensemble.pt")
fi
"${PYTHON_BIN}" -u scripts/stage65_evaluate.py \
  --checkpoint "checkpoints/stage65_v2/rssm_${q}_s${s}.pt" \
  --test-data "data/stage64/pendulum/${q}/test.npz" \
  --quality "$q" --train-seed "$s" --windows 100 --horizon 40 --device cpu \
  --out "runs/stage65_v2/eval/${q}/s${s}" \
  "${EXTRA[@]}"
