#!/usr/bin/env bash
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/download_d4rl_%j.out
#SBATCH --error=/home/hlx/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/download_d4rl_%j.err
set -euo pipefail
repo="$HOME/workspace/Diffusion-WorldModel-RL-stage13"
root="$HOME/workspace/Diffusion-WorldModel-RL"
cd "$repo"
PY="$HOME/.local/miniconda/envs/rl_stage42/bin/python"
mkdir -p "$root/data/d4rl_raw"
"$PY" -B scripts/stage130/download_d4rl.py --dataset hopper_medium_replay-v2.hdf5 --out "$root/data/d4rl_raw/hopper_medium_replay-v2.hdf5" --workers 24
"$PY" -B scripts/stage130/download_d4rl.py --dataset walker2d_medium_replay-v2.hdf5 --out "$root/data/d4rl_raw/walker2d_medium_replay-v2.hdf5" --workers 24
"$PY" -B scripts/stage130/download_d4rl.py --dataset halfcheetah_medium-v2.hdf5 --out "$root/data/d4rl_raw/halfcheetah_medium-v2.hdf5" --workers 24
