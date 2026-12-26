#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40:2
#SBATCH --time=01:30:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/mr_iql_multi_%j.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/mr_iql_multi_%j.err
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"; root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"
PY="$HOME/.local/miniconda/envs/rl_stage42/bin/python"
k=0
for id in 4 5 6 7 8 9 10 11; do
  if [ "$id" -lt 6 ]; then task=walker; seed=$((84+id)); else task=hopper; seed=$((84+id-6)); fi
  CUDA_VISIBLE_DEVICES=$((k % 2)) "$PY" -u scripts/stage130/train_stage13.py \
    --role iql --task "$task" --seed "$seed" --repo "$repo" \
    --config-dir "$root/runs/stage130_mr/configs" --output-root "$root" --profile full \
    --tag _mr --device cuda > "$root/runs/stage130/logs/mr_iql_multi_${task}_s${seed}.out" 2>&1 &
  k=$((k+1))
done
wait
