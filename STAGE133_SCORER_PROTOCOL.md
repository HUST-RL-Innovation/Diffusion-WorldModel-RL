# Stage 13.3 Step 1.1 protocol â€?pessimism / soft scoring + R16 on Holdout 96â€?07

2026-12-29, written and committed **before** any Step 1.1 result is read.
Branch: `stage13.3-pessimism`. Scope: zero-retraining scorer controls on the
existing 5-cell Holdout (Hopper/Walker IQL+TD3, HalfCheetah IQL; seeds 96â€?07).

## Arms (16 consecutive takeovers, same start/noise and same 32-DDPM pool)

- `B`: direct actor.
- `R16`: take the first (index 0) of the 32 DDPM samples, no Q used.
- `F16_mean`: argmax mean FQE (replicates Family A F16).
- `F16_minQ`: argmax of the 5-member minimum Q.
- `F16_lcb2`: argmax(mean âˆ?2Ã—std), no anchor fallback.
- `A16_lcb2`: argmax(mean âˆ?2Ã—std) in the pool; take only if its LCB > anchor
  LCB `(mean0 âˆ?2Ã—std0)`.
- `F16_soft`: scale-normalized softmax over mean Q, `z=(qâˆ’mean)/std`,
  `softmax(2z)` then multinomial sample; take selected action.
- `F16_iqlQ` (IQL cells only, 3 cells): IQL actor's own twin-Q
  `min(q1,q2)` argmax on the same 32-pool.

`B`, `R16`, `F16_*` use the same reset/start/noise. `F16_iqlQ` is absent for
TD3 cells (only 7 arms there). No hyperparameters tuned after this commit.

## Primary test family (33 tests, Holm-Bonferroni Î±=.05)

For each cell, six contrasts vs `B`: `F16_mean`, `F16_minQ`, `F16_lcb2`,
`A16_lcb2`, `F16_soft`, `R16` (30 tests), plus `F16_iqlQâˆ’B` for the 3 IQL cells
(33 tests). Paired bootstrap 20,000 (models & 64 resets); two-sided percentile
95% CI; bootstrap p = 2Â·min(Pâ‰?,Pâ‰?), floor 1/20000.

Secondary descriptive (no Holm): `F16_minQâˆ’F16_mean`, `F16_lcb2âˆ’F16_mean`,
`A16_lcb2âˆ’F16_mean`, `F16_softâˆ’F16_mean`, `F16_iqlQâˆ’F16_mean`, `R16âˆ’F16_mean`.

## Predictions & decision reading

- Predictions: minQ/lcb2/iqlQ will at best partially mitigate collapse (still
  below B) because 200k FQE is under-dispersed/OOD; softmax lowers effective
  selection pressure and may help Hopper, but random large steps may still hurt
  Walker; A16_lcb2 may reject more bad takeovers than A16.
- **Strongly strengthened mechanistic conclusion** if minQ/lcb2/IQL-Q all remain
  significantly below B in termination cells: standard pessimistic scoring is not
  enough; structural controls (K/locality/spacing) remain necessary.
- **Alternative branch** if a scorer is safe across the 4 termination cells and
  keeps HC positive: promote it to Step 1.2 dense1 Holdout as a candidate
  universal rule (replacing the h_data==0 heuristic).
- No claim of Holm significance for descriptive contrasts; report all 33 tests
  and all descriptive CIs. No result-dependent arm removal.

## Code hashes (SHA-256)

```text
385d948c1a5f8fd5cb54297c5d356bb2464d895e75db6c67bbd49bfb4e67227f  critic_pessimism_holdout.py
c3714dbc3cd11aa2c01bc5d6d71ad9d6f9e2aa108904431b2551b229778da361  critic_pessimism_summary.py
```

Any script change after run start invalidates the locked pre-registered analysis.
