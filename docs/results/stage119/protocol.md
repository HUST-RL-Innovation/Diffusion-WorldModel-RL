# Stage 11.9 R00–R02 protocol (frozen 2026-12-15)

Scope: Hopper four-role separation only. This run does not train Stage 12.0
models, does not use seeds 60–83, and does not modify the paper draft or the
GitHub main branch.

## Inputs

- Reference code: `stage11.8-adaptive-range` at `4e8aec0955422fd8bded452d57a6c36d953c9f7a`.
  The historical workspace checkout is `stage6-offline-online`; the Stage 11.8
  code snapshot and inputs live under `runs/stage118_range_20261215/`, which is
  the actual input source. R00 verified both.
- Models: `runs/stage118_range_20261215/models` — Hopper/Walker seeds 52–59,
  IQL actor, DDPM, five-member residual WM, FQE (64 `.pt` files).
- Offline data: Walker `data/stage104/walker2d/{train,val}.npz`; Hopper
  `runs/stage115_local_rank_20261212/hopper/{train,val}.npz`.
- Old deployment log: `runs/stage118_range_20261215/raw/test_064.jsonl.gz`
  (Hopper seed 52, resets 510000/510001, arms B/L/F).

## Roles

- **E**: actual deployed controller: pre-first-opportunity steps, non-intervention
  steps, and post-window steps.
- **H**: actor used only to define the nearest four candidates for L.
- **C**: actor used as the imagined continuation in the two-step WM score and
  as the terminal action fed to FQE.
- **Q**: FQE evaluator supplying both terminal Q aliases.

The DDPM proposal and WM are supplied by one block donor: block 0 uses the left
seed of a pair, block 1 the right seed. The noise seed for a pair is always the
left seed; noise is `default_rng([noise_seed, reset])` indexed by absolute time.
The initial opportunity is `default_rng([114, reset]).integers(5, 25)`, with up
to 16 opportunities every five steps and a 1000-step cap. Official early
terminations are retained.

## Arms and invariants

- Formal row: F, P4, L_Hleft, L_Hright. F and P4 are H-independent; L uses H=left
  or H=right. E, C and Q take all 2³ combinations inside each pair × block.
- QA: Hopper 52/53, resets 600000/600001, both blocks, all E/C/Q/H combinations,
  arms F/P4/L → 192 episodes.
- Old replay: Hopper seed 52, resets 510000/510001, E=H=C=Q=52, block 0,
  arms B/L/F → 6 episodes against Stage 11.8 raw records.

Hard checks before formal execution:

1. H-only: F and P4 full trajectories are identical; L first obs/pool/score are
   unchanged.
2. C-only or Q-only: first obs, pool and L nearest set are unchanged.
3. Repeat: identical invocation gives identical action indices, length and return.
4. Old replay: action indices, episode length and return match the Stage 11.8
   record; return tolerance 1e-5.
5. Formal rows: F/P4 first `near` is absent; all arms share first obs/exec/pool/score;
   H is absent from F/P4.

## R02 design

Four pre-fixed pairs: 52/53, 54/55, 56/57, 58/59. Hopper resets 601000–601063.
For each pair, both blocks, all 8 E/C/Q combinations and 64 resets, run F, P4,
L_Hleft, L_Hright:

```text
4 pairs × 2 blocks × 8 E/C/Q × 4 arms × 64 resets = 16,384 episodes
```

This is 256 matrix shards × 16 resets × 4 arms. No B arm is included in the
formal role difference.

## Estimands and inference

For each estimand Δ ∈ {F−L, F−P4, P4−L}:

- Fix the other roles, block and pair. Change role j from left to right, average
  over resets separately for even and odd reset offsets (32 each): d0, d1.
- Report `I_j = mean_conditions(d0 × d1)` in return². I is a stability product,
  not an average effect and not a variance share; `raw mean d` gives direction.
- Report E×H and C×Q double differences analogously.
- 20,000 paired bootstrap replicates resample complete starts within each parity
  half, preserving all model/role/arm pairings; master seed 119120.
- Main table: six role/interaction effects per estimand with unadjusted 95%
  percentile intervals and Bonferroni 6-comparison intervals. `stable_positive`
  requires the Bonferroni lower bound > 0 and all four leave-one-pair-out point
  estimates > 0.
- H on F−P4 and E×H on F−P4 are identically zero by construction; they are
  reported as a code-path check.

The role exchange mixes matched and mismatched components (E≠H, C≠Q). It is a
diagnostic factorial, not a deployment recommendation. The only claims supported
are those satisfied by the pre-specified stability rule.
