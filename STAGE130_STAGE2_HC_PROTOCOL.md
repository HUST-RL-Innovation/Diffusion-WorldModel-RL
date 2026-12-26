# Stage 13.0 Phase 3B-2 HalfCheetah protocol (dev seeds 84–89)

2026-12-26, written before HalfCheetah model evaluation results.

## Purpose

No early termination: test whether the convergence reversal / dense1 reverse
scaling is specific to Hopper/Walker falls, or whether RATSB2 remains safe in a
no-fall continuous-control task. Also tests the WM spread gate without a done-risk
signal (HalfCheetah has no early termination; `p_done` is uninformative).

## Data / models

- D4RL v2 `halfcheetah_medium-v2.hdf5` → `data/stage130/halfcheetah_medium`
  (900k train +100k val transitions; obs 17 / action 6).
- HalfCheetah obs/action dims match Walker; we reuse the Walker config structure
  with env `HalfCheetah-v5`, data root, and `stage130_hc` outputs.
- Seeds 84–89: IQL 200k; done-head WM 30k; DDPM 50k; 5-member FQE 100k.
- Candidate frozen: **RATSB2** β=0.6, cooldown 5, TR+DDPM pool, WM spread filter,
  DDPM override budget 2. No HalfCheetah-specific tuning.

## Evaluation / predictions

- 6 seeds, 64 starts (650000–650063); standard/dense5/dense1; B = direct IQL;
  20,000 paired bootstrap.
- Predictions:
  1. Without early termination, dense1 reverse scaling should be much smaller than
     Hopper/Walker if termination amplification is the main trap; if it is still
     large, optimizer's-curse/step-level misselection is the general cause.
  2. RATSB2 should remain non-inferior on standard/dense5/dense1; positive gain is
     not guaranteed on single-peak medium.
  3. `p_done` is uninformative; only WM spread filters OOD actions. Report gate
     behavior explicitly.
- No post-hoc change of β or budget based on HalfCheetah outcome.
