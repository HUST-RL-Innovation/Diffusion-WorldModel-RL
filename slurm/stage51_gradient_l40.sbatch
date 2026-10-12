#!/usr/bin/env bash
#SBATCH --job-name=stage51_grad
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-11%1
#SBATCH --time=04:00:00
#SBATCH --output=stage51_grad_%A_%a.out
#SBATCH --error=stage51_grad_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
"$PYTHON_BIN" - "$SLURM_ARRAY_TASK_ID" <<'PY'
import subprocess, sys
variants = ('full', 'no_q', 'no_imagine', 'neither')
seeds = (43, 44, 45)
index = int(sys.argv[1])
variant, seed = variants[index // 3], seeds[index % 3]
cmd = [sys.executable, '-u', 'scripts/stage51_gradient_probe.py',
       '--config', f'configs/stage51_{variant}_s{seed}.yaml', '--device', 'cuda',
       '--batches', '8', '--batch-size', '128']
print('Executing:', ' '.join(cmd), flush=True)
subprocess.run(cmd, check=True)
PY
