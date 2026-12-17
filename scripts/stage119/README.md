# Stage 11.9 — Hopper four-role separation

Run directory on hep0: `~/workspace/Diffusion-WorldModel-RL/runs/stage119_roles_20261215_1`.
This directory contains code snapshots, R00/R01 checks, 256 formal shards,
summary tables, and the role figure. It is separate from all prior run
directories; no original artifact was overwritten.

## Contents

- `code/`: Stage 11.9 runner (`run.py`, `roles.py`, `r00_check.py`, `role_stats.py`,
  `role_plot.py`, `array.sbatch`) plus the frozen handoff files.
- `checks/r00.json`: environment, model/data hash checks.
- `checks/invariants.json`, `checks/qa.jsonl.gz`: 192-episode R01 self-check.
- `checks/qa_passed.json`: gate for the formal run.
- `raw/mechanism_hopper_000.jsonl.gz` … `_255.jsonl.gz`: 256 formal shards,
  16 resets × 4 arms per shard.
- `summary/role_cells.csv`: 16,384 episode-level rows.
- `summary/role_effects.csv`: six effects for each estimand.
- `summary/role_pair_effects.csv`, `summary/role_leave_one_pair_out.csv`.
- `summary/role_effects.png/.pdf`: per-pair and pooled role-effect figure.
- `summary/role_checks.json`: formal row/count validation.

## Reproduction

Environment: `~/.local/miniconda/envs/rl_stage42/bin/python` (Python 3.10.20,
NumPy 2.2.6, PyTorch 2.6.0, Gymnasium 1.4.0, MuJoCo 3.3.4), single-thread CPU.

```bash
repo="$HOME/workspace/Diffusion-WorldModel-RL"
run="$repo/runs/stage119_roles_20261215_1"
models="$repo/runs/stage118_range_20261215/models"
old="$repo/runs/stage118_range_20261215"
py="$HOME/.local/miniconda/envs/rl_stage42/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# R00
"$py" -B "$run/code/r00_check.py" --repo "$repo" --run-dir "$run" \
  --models-dir "$models" --old-raw "$old/raw/test_064.jsonl.gz" \
  --old-run "$old" --stage118-code "$old/code" --source-run "$old" \
  --out "$run/checks/r00.json"

# R01 (192 self-check episodes + 6 old-replay episodes)
"$py" -B "$run/code/run.py" qa --repo "$repo" --run-dir "$run" \
  --models-dir "$models" --old-raw "$old/raw/test_064.jsonl.gz"

# R02: after qa_passed.json exists, array 1–255 (index 0 was run as the pilot shard)
sbatch --parsable "$run/code/array.sbatch"

# statistics and figure
"$py" -B "$run/code/role_stats.py" --run-dir "$run" --bootstrap 20000
"$py" -B "$run/code/role_plot.py" --run-dir "$run"
```

The matrix is copied at `JOB_MATRIX.csv`; only rows with
`phase=mechanism_hopper` should be submitted. The formal run used Slurm array
job `11313` (index 0 run in the foreground, then 1–255). No Stage 12.0 seeds or
new training runs were used.

## Verification notes

- R00: 64/64 model files, 112/112 checkpoint hashes, 17/17 input hashes.
- Reference commit is present. `bridge.py`, `evaluate.py`, `fit.py`, `rule.py`
  match the reference; `summarize.py` differs by a one-key rename
  (`oracle_arm` → `oracle`) in the run snapshot.
- R01: 192 QA episodes; H-only, C/Q-only, repeat, and old-replay checks pass.
  Old replay: 6 episodes, return difference 0, length and selection indices
  identical, prefix hashes identical.
- R02: 256 files, 4,096 reset rows, 16,384 episodes; all formal invariants pass.
- No test outcomes were used to change any rule after the protocol was fixed.
