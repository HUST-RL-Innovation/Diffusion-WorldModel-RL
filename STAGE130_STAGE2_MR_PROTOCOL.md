# Stage 13.0 Phase 3B-2 medium-replay protocol (dev seeds 84–89)

2026-12-26, written before medium-replay model training/evaluation results.

## Purpose

Test whether RATSB2 obtains a **statistically positive** gain on the multimodal
medium-replay data, where even a 200k single-peak actor may leave headroom. This is
a dev pilot on seeds 84–89; any positive claim needs a fresh holdout/task.

## Data

D4RL v2 HDF5 from the official rail mirror:

- `hopper_medium_replay-v2.hdf5` → `data/stage130/hopper_medium_replay` (402k transitions,
  402 episodes; 10% val);
- `walker2d_medium_replay-v2.hdf5` → `data/stage130/walker_medium_replay` (TBD manifest);
- exact conversion in `scripts/stage130/prepare_d4rl_dataset.py`; `next_observations`
  used directly; episode boundaries from `timeouts`; `terminals` retained for bootstrap.

## Models / candidate

Fresh actors trained on medium-replay for seeds 84–89 ×2 tasks: IQL 200k; done-head WM
30k; DDPM 50k; 5-member FQE 100k (shared-batch ensemble, same architecture as Stage 1).
**RATSB2** frozen: β=0.6, cooldown 5, TR+DDPM pool, WM filter, DDPM override budget 2;
local-TR overrides unrestricted. No retuning on medium-replay.

## Evaluation

6 seeds/task; standard (stride 5, 16 opportunities), dense5 (stride 5, 200),
dense1 (stride 1, 1000); same 64 starts (650000–650063); B = direct IQL.
Paired bootstrap 20,000 over 6 models ×64 starts.

## Predictions / decision

1. Standard/dense5: RATSB2 Δ vs B should be positive; goal is CI lower >0 on at least
   one task (the previous medium ceiling was near zero).
2. dense1: no collapse; ideally within ±50 and CI lower ≥ −150.
3. If dense1 collapses or gains remain zero, the medium-replay main-arena hypothesis
   is not supported and should be reported as such.

The same no-post-hoc rule applies; the 12-seed holdout/other tasks remain open.
