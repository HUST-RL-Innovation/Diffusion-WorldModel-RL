# Stage 13.0 Gate 3 pre-registration — RATSB2 holdout 96–107

2026-12-26, written before any holdout RATSB2 evaluation result. Dev seeds 84–89
were used for Stage 1; holdout seeds 96–107 are fresh.

## Frozen candidate

**RATSB2 (RATS with bounded global-DDPM authority)**

- candidate pool: anchor + 8×N(a_B, 0.05²) + 8×N(a_B, 0.15²) + 16 DDPM proposals;
- H=0 direct 5-member FQE ensemble (`μ`, `σ`); no WM rollout in the value score;
- WM used only as safety filter: `spread(a) ≤ 1.05·spread(a_B)+1e-5`,
  `p_done(a) ≤ p_done(a_B)+1e-5`; anchor always safe;
- Filter-Before-Argmax: `argmax_{safe} (μ−βσ)`; override iff `LCB(a*) > UCB(a_B)+1e-6`;
- β = **0.6** (single global value for both tasks), cooldown **c=5** after any override;
- **local-TR overrides are unrestricted; only global-DDPM overrides are budgeted at 2
  per episode** (`DDPM_BUDGET=2`). This is not the old total-override cap2.
- No online calibration; no task-specific hyperparameters.

Stage 1 dev reference (pre-holdout): 12k Hopper +106.6 [2.8,212.5], Walker +21.7;
200k standard +74.4/−1.1, dense5 −13.3/+21.6, dense1 +2.1/+25.5 (Hopper/Walker).

## Holdout pipeline

- Seeds 96–107, 24 models; fresh IQL 200k, Twin-Q FQE/dev evaluations exist from Gate 2;
  for RATS, fresh 5-member FQE ensembles are trained on the holdout actors (100k steps).
- Done WM 30k and DDPM 50k of the holdout bundle (already trained for Gate 2) are used.
- `rats_eval.py --seed-base 96 --half 12 --betas 0.6 --cooldown 5 --pool-mode mix \
  --ddpm-budget 2 --tag RATSB2`; standard / dense5 / dense1; 96 shards each; 64 starts.
- Paired bootstrap over 12 models ×64 starts (20,000 resamples), 95% intervals for
  Δ vs B per task; same resamples for all variants.
- Primary endpoint: RATSB2 Δ vs B.

## Decision rule (two tasks; no multiplicity for safety)

1. standard: `d ≥ −20` and CI lower `≥ −100`;
2. dense5: `d ≥ −20` and CI lower `≥ −100`;
3. dense1: `d ≥ −50` and CI lower `≥ −150`;
4. no catastrophic dense1: `d ≥ −100`;
5. positive: at least one of standard/dense5 has CI lower `> 0`.

- **GATE 3 PASS** iff (1)–(4) and (5).
- **GATE 3 SAFETY-ONLY** iff (1)–(4) but not (5).
- **GATE 3 FAIL** otherwise.

A safety-only result supports “safe monotonic repair” but not a positive-gain method
claim. Any breadth claims require resolving Minari medium-replay/HalfCheetah data and
TD3+BC; those datasets are not yet available. The Hopper Z-score separation caveat
from Stage 1 remains and must be reported regardless of the Gate 3 outcome.
