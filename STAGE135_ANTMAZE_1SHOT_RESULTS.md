# Stage 13.5 Task 3 — AntMaze 1-shot gate: PASS

2026-12-30/31 · branch `stage13.5-cql-fix` · D4RL v2 `antmaze-umaze-v2` and
`antmaze-medium-diverse-v2` · single seed 134 · Kostrikov-style IQL 1M steps ·
reward shift `r - 1.0` · Gaussian actor · true `timeouts` trajectory split ·
validated D4RL-compatible environment · 64 evaluation resets.

## Gate result

| Task | IQL success | Wilson 95% CI | Gate threshold | Gate |
|---|---:|---:|---:|---|
| umaze | **55/64 = 85.9%** | [75.4%, 92.4%] | ≥75% | **PASS** |
| medium-diverse | **46/64 = 71.9%** | [59.8%, 81.4%] | ≥55% | **PASS** |

> **Stage 13.6 reproducibility note (2026-12-31 20:30 CST):** re-running the
> current `iql_antmaze_*_s134.pt` checkpoint gives umaze 58/64 = 90.6% and
> medium-diverse 47/64 = 73.4% on the same 64 resets.  The Stage 13.5 JSON
> values (85.9%/71.9%) are not reproducible from the rewritten current file
> (checkpoint mtime 02:25:01 vs old eval JSON 02:25:44; exact rewrite cause not
> logged).  Both old and new values pass the pre-registered thresholds, so the
> PASS stands; Stage 13.6 uses the current deterministic checkpoint.  See
> `STAGE136_ANTMAZE_PILOT_ERRATA.md` Addendum 2.

- Mean episode length: umaze 242.2 / 700; medium-diverse 528.6 / 1000.
- Mean sparse return equals success rate.
- **Strict 1-shot gate PASSES** (both thresholds met on seed 134). Per the
  Stage 13.5 roadmap, AntMaze is no longer closed; the next step is the 5–7
  day CCF-A expansion (6–12 seeds, DDPM proposals, FQE, causal probes).
- The earlier Stage 13.4 seed-134 result (umaze 62.5%, medium 0%) used the
  missing-reward-shift deterministic IQL and pseudo-episode split; it is
  superseded by this gate, not contradicted.

## What changed

1. **True trajectory split** (`prepare_antmaze_dataset.py`): split at
   `timeouts` only; `terminals` retained as per-transition goal/done flags.
   umaze: 1427 trajectories → 1284 train / 143 val; medium-diverse: 1000 → 900
   / 100. No trajectory overlap.
2. **Reward shift** (`--reward-shift -1.0`): D4RL sparse `{0,1}` rewards become
   `{-1,0}` per Kostrikov IQL AntMaze. Training logs now show bounded negative
   values throughout (umaze final q_mean −50.7, v_mean −50.0; medium
   q_mean −74.5, v_mean −74.0) instead of the old non-negative Q/V drift.
3. **Gaussian actor** (`--gaussian-actor`): state-independent learnable
   `log_std`, weighted Gaussian NLL (`Normal.log_prob` sum over action dims),
   evaluation with the mean action; deterministic-tanh MSE is unchanged for
   other tasks.
4. **Validated environment**: `antmaze_d4rl_env.py` from Stage 13.4 (D4RL
   1.1 ant.xml dynamics, D4RL U_MAZE_TEST/BIG_MAZE_TEST maps with y-flip rows,
   29-D qpos+qvel, D4RL reset/goal noise, success radius 0.5). First-step
   dataset replay error ~0.0025 max absolute; see
   `STAGE134_ANTMAZE_GATE_RESULTS.md`.

## Per-seed check

Only seed 134 was trained for the one-shot gate (new seed range not yet
trained; prior `stage134_antmaze` seed-134 models used the buggy configuration
and are not mixed in). The PASS is therefore a single-seed gate result, as
pre-registered; multi-seed expansion is required before any paper claim.

## Immediate next steps (CCF-A branch opened)

1. Train additional IQL seeds on umaze and medium-diverse with the fixed
   reward shift, Gaussian actor and true trajectory split (target 6–12 seeds).
2. Train diffusion proposal models and FQE critic ensembles for AntMaze
   observations/actions (29-D, 8-D action).
3. Run F1 / F16 / A16 / G4_true4 / L16 / Burst probes with the validated
   D4RL-compatible environment and check the out-of-domain prediction:
   AntMaze has no fall termination in data, but continuous Q-max search may
   induce physical flipping/wall-sticking with selection-pressure collapse and
   K / locality / spacing mitigation.
4. Do not write AntMaze into the paper until the multi-seed expansion and
   causal probes are complete and independently audited.

## Files

```text
STAGE135_ANTMAZE_1SHOT_RESULTS.md
docs/results/stage135_antmaze/eval_{umaze,medium_diverse}.json
runs/stage135_antmaze/eval_{umaze,medium_diverse}.json
checkpoints/stage135_antmaze/iql_antmaze_{umaze,medium_diverse}_s134.pt
runs/stage135_antmaze/iql_antmaze_{umaze,medium_diverse}_s134/training.csv
scripts/stage130/prepare_antmaze_dataset.py
scripts/stage76_train_iql.py
models/stage76/iql.py
```
