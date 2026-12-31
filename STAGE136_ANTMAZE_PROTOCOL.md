# Stage 13.6 Phase 3B protocol — AntMaze unseen-seed confirmatory campaign

Locked 2026-12-31 20:33 CST, branch `stage13.6-ccfa`, after Phase 3A s134
pilot gates all passed and **before any Phase 3B seed was trained or
evaluated**.  s134 is pilot-only; it is excluded from every Phase 3B endpoint.

## 1. Pilot outcome that motivates 3B (s134 only; see Phase 3A report)

- Gate 1 (FQE): plain 15k and CQL margin α=.005 at 15k both pass on both tasks;
  α=.010 also passes; α=.005 selected because it is the smallest passing α
  (see `STAGE136_ANTMAZE_PILOT_ERRATA.md`).  The 100k plain FQE failed umaze
  TD RMSE (5.579) and is preserved only as failed evidence.
- Gate 2 (DDPM): current checkpoint B umaze 58/64 = 90.6%, R16 79.7% (≥10%),
  so 50k DDPM is not underfit.  Stage 13.5's 85.9% is not reproducible from the
  current rewritten checkpoint; both pass the pre-registered gate (Addendum 2).
- Gate 3 (physical probes, 64 resets): short-window F16 changes success by
  −6.2 pp (umaze) and +6.2 pp (medium-diverse), while dense1 `F_H0`,
  `CQL_F_H0`, `IDQL_exp90` all reach **0%** success on both tasks, with
  `stall_all` 90–100% and **no increase in flip fraction** on medium-diverse
  (B 0.161 vs F_H0 0.006).  `L_H0` partially rescues umaze (53.1%) but not
  medium (3.1%).  The s134 physical pattern to be tested out-of-seed is:
  **full-horizon action maximization in AntMaze causes navigation stalling /
  wall-sticking more than flipping, and short-window exposure is comparatively
  benign or even helpful on medium-diverse.**

## 2. Seeds, assets, and training recipe

- **New seeds s135–s142 (n=8), both umaze and medium-diverse**; s134, 84–107,
  96–107 are excluded.  No seed may be dropped.  An optional n=12 extension
  (s143–s146) requires a written addendum before any 3B result is read and all
  12 seeds must then be reported; primary locked analysis is n=8.
- IQL: 1M steps, `--kostrikov-iql --reward-shift -1.0 --gaussian-actor`,
  hidden 256, batch 256, τ=.9, β=10, γ=.99, lr 3e-4, true-timeout split data.
- **Base-policy admission (before any search):** run 64 resets/seed with
  `antmaze_eval.py`.  Mean success across 8 seeds must be ≥75% (umaze) and
  ≥55% (medium-diverse).  Report every seed and mean; low seeds are not
  removed.  Failure stops 3B with an honest negative report.
- DDPM: 50k steps, 16 diffusion steps, hidden 256, obs-conditioned; same
  recipe as s134.
- FQE: plain **15k** steps and calibrated CQL **margin α=.005, 15k** steps
  (the pilot-selected step/α); reward shift −1.0, reward_scale 0.1,
  bootstrap `1 − terminals`, 5 critics, seed-matched.
- **FQE calibration gate:** all 16 plain models: finite, `val_td_rmse < 5.0`,
  `val_q_mean` inside umaze [−75,−35] / medium [−100,−50].  All 16 CQL models:
  finite, `val_td_rmse < 5.0`, `q_cql/q_plain ∈ [0.75,1.05]`, `ood_gap > 0`.
  Any failure stops evaluation and is reported; no seed exclusion or unseen α.
- **DDPM sanity gate:** mean `R16` umaze success across 8 seeds ≥10%; mean `B`
  umaze ≥75%.  If it fails, fix DDPM capacity/steps before causal evaluation.
- Artifacts: IQL `checkpoints/stage136_antmaze/iql/iql_antmaze_{task}_s{seed}.pt`;
  DDPM `checkpoints/stage136_antmaze/diff/diff_antmaze_{task}_s{seed}.pt`;
  plain FQE `checkpoints/stage136_antmaze/plain/fqe_antmaze_{task}_s{seed}.pt`;
  CQL FQE `checkpoints/stage136_antmaze/margin_a0.005/fqe_antmaze_{task}_s{seed}.pt`.

## 3. Evaluation design

- 64 starts per seed (`650000–650063`), start `U{5..24}` via
  `default_rng([114, reset])`; noise `default_rng([seed, reset])`; horizon
  700 (umaze) /1000 (medium-diverse); same reset/start/noise across arms.
- Short-window 9 arms: `B`, `R16`, `F1`, `F16`, `A16`, `G4_true4`, `L16`,
  `F16s5`, `Burst` (Stage 13.2 schedule definitions; `G4_true4` truly samples
  4; others share the same 32-sample pool).
- Dense1 5 arms: `B`, `F_H0`, `L_H0`, `CQL_F_H0`, `IDQL_exp90`.  `CQL_F_H0`
  uses the selected α=.005 critic; `IDQL_exp90` uses the full IQL checkpoint
  (q1, q2, v, actor) with τ=.9, 32 proposals, every step from start.
- Per-episode metrics: success, return, length, calls, `flip_frac`
  (`up_z<0` or `z<0.30`), `stalled` (unfinished and any 100-step xy
  displacement <0.5), `stall_all_rate` (mean stalled over all episodes; also
  report stall among unfinished), `min_goal_dist`.
- Secondary exploratory (not in the family): medium-diverse mid-episode
  start `U{50..149}` for key arms, and all descriptive arms/contrasts.

## 4. Pre-registered hypotheses and 18-test Holm family

Two-level paired bootstrap: resample 8 seeds and 64 resets within seeds,
20,000 replicates (seed 13606), two-sided 95% percentile CIs; two-sided
bootstrap p-value with floor 1/20000; Holm step-down across all 18 tests,
α=.05.  Tasks are never pooled.  Family locked in
`STAGE136_ANTMAZE_FAMILY.json` (SHA-256
`d802b5be677bdb0e44199423772e5b8a3cf0d782042ff89ce6e0bfa03ba4582b`):

- **H-AM1 (continuous search degradation in a no-fall domain)** — 4 tests:
  per task, short `F16 − F1` success and dense1 `F_H0 − B` success.
  Pilot-expected signs: short not necessarily negative; dense1 strongly
  negative.
- **H-AM2 (physical instability basin)** — 4 tests: per task, dense1
  `F_H0 − B` on `stall_all_rate` and `flip_frac`.  Pilot-expected sign for
  stall is positive; flip is tested two-sided because the s134 pilot showed
  stalling rather than flipping on medium-diverse.
- **H-AM3 (causal mitigation transfer)** — 10 tests: per task
  `G4_true4 − F16` (short), `Burst − F16s5` (short), `L_H0 − F_H0` (dense),
  `CQL_F_H0 − F_H0` (dense), `IDQL_exp90 − F_H0` (dense), all on success.
  Two-sided; pilot-expected signs are positive for locality/gating mitigations
  and weak/zero for CQL/IDQL rescue, but no forced direction.

All other arms, returns, min-goal distance, mid-start and descriptive contrasts
are reported with paired CIs but are outside the confirmatory family.

## 5. Claims and stop-loss

- Base admission, FQE calibration, or DDPM sanity failure → stop 3B; report
  the failed gate and do not launch search evaluation.
- A mitigation is called *supported* only if its Holm-adjusted two-sided
  p<.05; otherwise report the point estimate and CI without a confirmatory
  claim.  A short-window effect that is task-dependent is reported as such;
  do not force a single cross-task narrative.
- The s134 pilot was severe (dense1 0%); 3B is allowed to find a smaller or
  absent effect.  Either direction is reported.  All 8 seeds and all arms are
  included; no post-hoc seed, arm, metric, or start changes.

## 6. Code/family hashes at lock

```text
d802b5be677bdb0e44199423772e5b8a3cf0d782042ff89ce6e0bfa03ba4582b  STAGE136_ANTMAZE_FAMILY.json
89567fdc4b00044cf1b4a85c6bff1aeef8d0ac5065fee4049d14442c344d0d23  scripts/stage130/antmaze_causal_probes.py
9790a48aea88b667c6217c5a68144df190d0d3947962879cfc8e941958e00be9  scripts/stage130/stage136_antmaze_probe_summary.py
0ffa4d9b21ef5e7c814e12edfa609a374bad757df97b6e9d0e39575305cb4147  scripts/stage130/stage136_antmaze_iql_seeds.sbatch
71fd479cf548cc33a6b4f9d016e595f0bab10a662d0d8d923b05cc99db2a1327  scripts/stage130/make_stage136_antmaze_seed_configs.py
```
