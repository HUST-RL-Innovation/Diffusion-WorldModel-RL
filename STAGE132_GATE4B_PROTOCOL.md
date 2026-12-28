# Stage 13.2 Gate 4B protocol — 5-cell holdout 96–107

2026-12-28, written before any Phase C holdout evaluation. Branch/commit at writing:
`stage13.1-rats`; A1–A3/B1/B2 results already known. **B1 → RPF closed; B2 → MR
excluded from the main confirmatory table.** This protocol covers the remaining
5 cells: Hopper IQL, Walker IQL, Hopper TD3+BC, Walker TD3+BC, HalfCheetah IQL.

## Frozen definition: HR-Search (offline hazard-routed minimal guardrail)

Read the offline training-set empirical termination rate
`h_data = mean(terminals)` (no online interaction, no task-specific tuning):

- `h_data == 0` → **F_H0**: 32 DDPM proposals, direct mean of the 5-member FQE,
  argmax, no anchor/gate/cooldown at every dense1 opportunity.
- `h_data > 0` → **TR16**: anchor + 16 local Gaussian proposals (8×σ=.05,
  8×σ=.15), WM filter, LCB>UCB gate (β=0.6), cooldown 5, **zero DDPM**.
- This choice follows E1–E6/E6: TR16 was the cleanest safe local search on
  Walker/HalfCheetah; Stage1 TR-only was safe on Hopper dense1; F_H0 is the
  strongest no-termination search. No hyperparameter changes after freeze.
- `h_data` uses only training-data terminal flags; `terminals|timeouts` are not
  target labels. Values will be recorded in `STAGE132_GATE4B_DATA.md` before eval.

## Holdout / arms

- Seeds **96–107** (12 unseen seeds), 64 starts (650000–650063), t0 U{5..24};
  same reset/noise across arms.
- 200k actors for all 5 cells; additionally 12k actors for Hopper/Walker IQL
  (already trained; secondary only), TD3/HC 12k if trained.
- Family A (causal short-window, all 5 cells ×5 =25 tests): B, F1, F16, A16,
  F16s5, G4_true4, L16, Burst; endpoints F16−F1, A16−B, G4_true4−F16,
  L16−G4_true4, Burst−F16s5. Holm α=.05 across 25. Expected signs as in A1.
- Family B (dense1 policy, all 5 cells ×`HR-Search−B` =5 tests): two-sided
  bootstrap 20,000, Holm α=.05. Descriptives: F_H2, F_H0, L_H0, TR16, RATSB2.
  **Safety criterion (pre-registered):** for the four termination cells,
  HR−B 95% CI lower > −100 and no cell has a model mean drop >500; HC HR−B
  lower >0 required for a positive non-termination claim.
- 12k IQL Hopper/Walker: secondary, same HR definition; report HR−B, TR16−B,
  RATSB2−B by standard/dense1; no primary claim unless pre-registered here —
  treated as exploratory because only IQL 12k assets exist at protocol time.
- All CIs two-sided; paired bootstrap resamples models and 64 resets; no seed or
  arm removal. No adaptation after seeing holdout.

## Status gates

- B1 KILL → no RPF in main article; report as negative calibration diagnostic.
- B2 KILL (Hopper 1476<2500, Walker 2383<3000) → MR excluded from main table.
- If Family A/B fails or assets incomplete, report as incomplete/exploratory, not
  as a confirmatory pass.

## Not pre-registered here

- Secondary trace/postural analyses, inference latency, per-model wins, and
  `R16`/`U4` contrasts are descriptive only.
- No HR tuning; no new β/budget; no post-hoc change of h_data threshold.
