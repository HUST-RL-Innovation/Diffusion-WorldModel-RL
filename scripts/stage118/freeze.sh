#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
sha256sum -c design.sha256
sha256sum -c decision.sha256
test "$(find models -maxdepth 1 -name '*.pt'|wc -l)" -eq 64
test "$(find cal -name 'offline_*.json'|wc -l)" -eq 28
test ! -e predictions.json
"$HOME/.local/miniconda/envs/rl_stage42/bin/python" -B code/rule.py predict
sha256sum models/*.pt models/*.yaml > checkpoints.sha256
sha256sum predictions.json cal/*.json checkpoints.sha256 design.sha256 decision.sha256 > frozen.sha256
date -Is
cat predictions.json
