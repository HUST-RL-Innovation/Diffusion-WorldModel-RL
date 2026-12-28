# Stage 13.2 Holdout protocol — Hopper/Walker IQL, seeds 96–107

2026-12-28, written and committed **before** any holdout result is read.
Scope: Phase A1 confirmatory dose-causal endpoints on the existing holdout models.
No adaptation of arms, endpoints, seeds, or hyperparameters after holdout reading.

## Data / models

- Holdout `96–107` (12 previously unseen seeds ×2 tasks = 24 IQL 200k models),
  existing `checkpoints/stage130_holdout/` and `checkpoints/stage130_ens_holdout/`.
- 64 starts per model: resets 650000–650063; pre-registered t0 ~ U{5..24} via
  `np.random.default_rng([114, reset])`; action-noise seed
  `np.random.default_rng([seed, reset])`.
- Same arms/models/resets; all arms compared pairwise on identical model/reset pairs.

## Arms (8, frozen)

`B` direct; `F1` one F(Q-max of 32 DDPM) takeover; `F16` 16 consecutive F takeovers;
`A16` 16 consecutive anchor-included Q-max takeovers (take only if Q>Q(aB));
`F16s5` 16 F takeovers spaced every 5 steps (window 0..75);
`G4_true4` 16 takeovers, **truly generate and score only 4 DDPM samples**, Q-max;
`L16` 16 takeovers, sample 32, choose Q-max among nearest 4 to aB;
`Burst` 16 F takeovers in two bursts (0..7 and 68..75).
`G4_true4` uses an independent fresh sample of 4; other 32-sample arms share the same
first-step pool/noise by construction.

## Primary endpoint family (2 tasks ×5 = 10 tests, Holm-Bonferroni α=0.05)

1. `F16 − F1` — repeated exposure; two-sided, expected <0.
2. `A16 − B` — naive anchor inclusion; two-sided, expected <0.
3. `G4_true4 − F16` — selection-pressure reduction (K=32→4, 8× fewer samples);
   two-sided, expected >0.
4. `L16 − G4_true4` — locality addition; two-sided, expected ≥0 (Walker larger).
5. `Burst − F16s5` — temporal spacing at equal 16 opportunities and same 0..75 window;
   two-sided, expected <0 (Walker larger).

- Paired bootstrap 20,000 resamples (models and 64 resets), percentile 95% CI.
- Bootstrap p-value = 2×min(P(boot≤0), P(boot≥0)), floor 1/20000; Holm-Bonferroni
  step-down across the 10-test family; `holm_sig` reported.
- No directional one-sided shortcut; all CIs reported two-sided.
- Primary analysis uses `dose_holdout_summary.py`; no arm removal / no seed removal.

## Secondary / descriptive (not in Holm family)

- Full arms table: return, length, termination, early100, calls, executed,
  decision-ms per call/total, recovered rate.
- `state_trace` at t0..t0+25: height `obs[0]`, angle `obs[1]`, `||a−aB||₂`.
- Descriptive paired contrasts: `F16−B`, `A16−B`, `G4_true4−B`, `F16s5−F16`,
  `Burst−F16`, `L16−B`, etc.
- `R16`/`U4` are not in this pre-registered holdout family; dev-only evidence.

## Phase A3 (separate exploratory counterfactual, not a confirmatory endpoint)

Same 24 models/resets under `gym.make(..., terminate_when_unhealthy=False)` for
Hopper/Walker, arms B/F1/F16/G4_true4/L16 (all 8 arms stored). Endpoints are
descriptive: return/length, first unhealthy step, unhealthy count, recovery.
No primary claim from A3; it isolates the termination rule's role.

## Phase A2 (zero-retrain baseline cells)

Add `L_H0` (nearest4 DDPM, direct mean-FQE) and fill missing dense1 cells:
TD3 Walker F_H2/L_H2/L_H0; TD3 Hopper L_H2/L_H0; HC L_H0; IQL Hopper/Walker L_H0.
No retraining; 24 shards per cell; 4 tasks/node max.

## Code hashes (SHA-256)

```text
220f949c67c34170b36f332ba1b2cdd6210a8e6ac7bfd70b4ccfcc386cbf2f28  dose_holdout.py
9c4ecc7cc806158f1d923c96256563fe7f28a9afdd93490f606f000d4c2a489e  dose_holdout_summary.py
```

If a script changes after run start, the changed hash invalidates the pre-registered
analysis; any fix must be recorded and treated as exploratory.
