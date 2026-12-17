# R04 protocol — independent W′/Q′ offline rescoring (frozen before evaluation)

Frozen 2026-12-16 before any seed 60–83 model or simulator return was read.

## Development inputs

- Seeds 52–59 for Hopper and Walker (Stage 11.8 models).
- For every task/seed, add W′ (five-member world model, init seed `20000+s`)
  and Q′ (FQE for the same frozen IQL actor, fit seed `10000+s`, 30,000 updates).
- No new IQL, DDPM, or base model; no Stage 12.0 seeds.

## Offline state and action selection

- Per task, select 256 states from `val.npz` at in-episode steps 5–99, sorted by
  data row, using `default_rng([120, task_code])` without replacement.
- Two fixed candidate pools per state. Pool noise seed is
  `default_rng([120, task_code, row, pool]).integers(0, 2^63-1)`.
- Each pool: 32 DDPM actions from the original proposal; `aF` = original W/Q
  WM-score argmax over all 32; `aL` = argmax over the 4 nearest to the IQL action.
  Keep actions and continuation actor fixed when rescoring.
- Main method: W′+Q′; controls: same W/Q, W′ only, Q′ only, direct Q′.
  `g = mean_{512 pools}[S′(aF) − S′(aL)]`; choose F iff g > 0, else L.

## Old-group gate

Old deployment grids: initial test and repeat deploy.

- Hopper: 510000–510127 and 590000–590127.
- Walker: 500000–500127 and 580000–580127.

For each task/batch, compare the chosen L/F assignment with frequency-preserving
shuffle (same p_L, p_F). Hopper gate passes only if both L and F are selected and
matched − shuffle > 0 on both batches. Walker is descriptive.

If the gate fails, no new-seed method validation and no R05–R08 model training are
started; the R04 prediction is frozen as a negative result.
