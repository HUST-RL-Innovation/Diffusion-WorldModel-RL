#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/prep_data_%j.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/prep_data_%j.err
set -euo pipefail
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"
PY="$HOME/.local/miniconda/envs/rl_stage42/bin/python"
"$PY" -B scripts/stage130/prepare_minari_dataset.py --dataset mujoco/hopper/medium-replay-v0 --out-dir "$root/data/stage130/hopper_medium_replay" --download
"$PY" -B scripts/stage130/prepare_minari_dataset.py --dataset mujoco/walker2d/medium-replay-v0 --out-dir "$root/data/stage130/walker_medium_replay" --download
"$PY" -B scripts/stage130/prepare_minari_dataset.py --dataset mujoco/halfcheetah/medium-v0 --out-dir "$root/data/stage130/halfcheetah_medium" --download
