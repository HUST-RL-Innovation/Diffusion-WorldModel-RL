# Stage 13.7 | AntMaze transfer and motion diagnostics

2027-01-01 CST. Freeze before smoke and new simulations. Parent 73d5afb.
**Directed follow-up after reading 3B**, reusing its seeds. Exploratory,
separate from both Stage 13.6 Holm families. No inclusion or exclusion by outcome.

* U-Maze and Medium-Diverse, s135–142 only, 64 resets 650000–650063 each.
  Reuse the 3B adapter, actor, DDPM, plain and margin .005 FQE. Same initial
  step drawn in [5,24] from [114,reset], per-time noise from [seed,reset],
  700/1000 step limits. No tuning. 128 shards × 8 starts × 8 arms.
* Replay B, F_H0, L_H0, verifying each against historical success, length,
  calls, overrides, flip and closest distance. Compare CQL_L_H0, F_H0_s5,
  CQL_F_H0_s5, L_H0_lcb2, CQL_L_H0_lcb2. Sample K=32, local means closest
  four by squared distance to B's action, stable tie order. Local mean-Q uses
  the 3B batch of 32 before restricting selection. LCB scores four and
  replaces B iff the best mean minus two SDs exceeds that same score for B.
  Stride five uses B between interventions. No model rollouts.
* Smoke on the first reset of each task, excluded as distinct evidence.
  Stop on replay or integrity mismatch. Record any technical amendment
  before resubmission. Check all seeds and shards before interpreting.
* Per task report absolute success, paired change vs B, matched CQL minus
  plain for each structure, both s5 vs matching dense global, both
  LCB vs matching local, and CQL s5 vs CQL local LCB. Use historical CQL_F_H0
  only for the matched success contrast. Show positive seed means out of 8.
  Paired crossed bootstrap, 20,000 draws, RNG 13701, resample seeds and
  shared reset IDs separately. Percentile 95% intervals are marginal.
  No equivalence, multiplicity-adjusted or fresh holdout claims.
* Measure unconditional post-action xy radius from the first post-action point
  (max, index 150 capped at final index), mean displacement per step,
  fraction of 20-step windows with net displacement <.25 (zero if no windows),
  executed/calls (zero if no calls), executed/episode length, closest distance
  and flip fraction. Compare F_H0 and L_H0 to B on motion. Net displacement
  allows circling. Do not infer contact, trapping or causal mediation.
* Audit existing raw records separately. Hopper 96–107 by base seed mean
  <3000, [3000,3200), >=3200, plus full and per-seed views. No dropped middle.
  AntMaze 3B dense five arms, all and failed-only, distance quantiles,
  flip prevalence and first onset among ever-flipped. These are descriptive.
* Stop after closure, no extra seeds, algorithm sweeps or new domains.
  Optional TD3+BC extension requires separate capacity and schedule review.
