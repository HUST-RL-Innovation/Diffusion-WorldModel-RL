#!/bin/bash
#SBATCH --job-name=stage5_action_probe
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=stage5_action_probe_%j.out
#SBATCH --error=stage5_action_probe_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON=/home/hlx/.local/miniconda/envs/rl_stage42/bin/python
"$PYTHON" -u scripts/stage5_probe_ranker.py \
  --config configs/stage5_pendulum.yaml \
  --device cuda \
  --probe-every 5 \
  --output runs/stage5/action_probe
