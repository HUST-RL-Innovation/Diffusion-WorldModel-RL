# Stage 13.1 RPF / independent-target FQE diagnostic (Hopper, seeds 84–89)

2026-12-27, written before RPF evaluation results.

## Motivation

User audit showed `train_fqe_ensemble.py` used a shared mean target and shared batch,
likely collapsing the 5 members; Hopper 12k vs 200k Z-scores did not separate.
We implement a first small controlled repair:

- **independent target per member**: each member regresses to its own target net
  `Q_target_m(s',a')`; no mean target;
- **Randomized Prior Functions**: each member has a fixed random MLP prior added to
  the normalized state-action input; prior parameters are fixed and never receive
  gradients; main-net gradients remain active;
- shared batch (for compute efficiency), 5 members, 100k steps, same data.

## Scope

Hopper only, seeds 84–89, 12k and 200k actors: 12 models (6 per step). Small
controlled diagnostic; no new holdout. Per-node ≤4 jobs.

## Measurements / predictions

1. `ens_std` should increase relative to old ensemble (old Hopper ~0.42–0.45).
2. Z distribution: expect larger high-Z tail at 12k than 200k on standard; if not,
   report that the repair did not produce the intended separation.
3. RATSB2 (β=0.6, DDPM budget 2) dense1/standard returns vs old RATSB2;
   old Hopper 200k dense1 +2.1, 12k dense1 +307.6; no post-hoc tuning.
4. This is a diagnostic, not a method claim; single repair variant, no seed
   cherry-picking.
