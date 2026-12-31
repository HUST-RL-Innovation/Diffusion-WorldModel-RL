# Stage 13.6 protocol — Phase 1A/1B and Phase 3A pilot

Locked 2026-12-31 19:44 CST, branch `stage13.6-ccfa`, **before** reading any
complete Phase 1A/1B or AntMaze result.  At lock time only engineering smoke
runs (1 reset; Phase 1A smoke truncated at 100 steps) had been inspected, and
both CPU arrays were still running.  This document fixes the analysis rules;
Phase 2 and Phase 3B get separate pre-registrations after their gates.

## 0. Resource deviation from the roadmap

The roadmap assumed an idle `hepnode0` with 4×L40.  Live verification at
19:34 CST: `hepnode0` has **no GPUs** (`Gres=(null)`; `srun --gres=gpu:1`
fails), 128 CPUs and ~1 TB RAM; `hepnode1` and `hepnode3` each have 2×L40 and
are running 4 `bjh` jobs (2 GPUs/node, expected up to ~23:16 CST); `hepnode2`
is still draining.  Decision: run CPU Phase 1A/1B on `hepnode0`; queue GPU
Phase 3A/2 on `hepnode1,hepnode3` only, never `hepnode2`; do not wait for
`hepnode0` GPU jobs.  Any delay to Phase 3A is a resource fact, not a result.

## 1. Phase 1A — calibrated CQL × structural controls, dense1, dev 84–89

- Zero retraining.  Models: Hopper/Walker `checkpoints/stage130`, HalfCheetah
  `checkpoints/stage130_hc`.  Plain FQE: `stage130_ens_200k` (Hopper/Walker)
  and `stage130_ens_hc` (HC); calibrated CQL FQE:
  `checkpoints/stage135_cql/margin_a0.01`.
- 3 tasks ×6 seeds ×64 resets (`650000–650063`), start
  `U{5..24}` from `default_rng([114, reset])`, noise seed
  `default_rng([seed, reset])`; full episode horizon 1000; same reset/start/
  noise for every arm and both FQE tags.  Each reset runs B once (shared).
- Arms: `B`, `F_H0`, `G4_H0` (first 4 of the 32 proposals), `L_H0` (nearest 4),
  `F_H0_s5` (every 5th step from start), `A_H0_lcb2` (32 + anchor, symmetric
  LCB β=2), `L_H0_lcb2` (nearest 4 + anchor, symmetric LCB β=2), `TR16`
  (anchor + 16 local Gaussian, 8×σ=.05 + 8×σ=.15, WM filter, LCB>UCB β=.6,
  cooldown 5, zero DDPM), `RATSB2` (anchor + 16 local + 16 DDPM, WM filter,
  LCB>UCB β=.6, cooldown 5, DDPM budget 2).  TR16/RATSB2 call existing
  `rats_eval.rats_step`.
- Primary analysis: per-task paired two-level bootstrap (20,000; models and
  64 resets; seed 13601) for `arm − B` and `CQL − plain` (same arm),
  two-sided 95% percentile intervals, model wins, per-seed means, worst-seed
  delta.  This is dev/mechanistic, not a confirmatory Holdout claim; no Holm
  gate is applied to Phase 1A.
- **Pre-specified selection rule for Phase 2 (up to 2 CQL+structural arms):**
  1. A CQL arm is *safe-eligible* on a task if its mean Δ vs B > −100 and no
     individual seed has mean Δ vs B < −500.  For the combined criterion an
     arm must be safe-eligible on both Hopper and Walker.
  2. Among arms satisfying (1), rank by HC mean Δ vs B descending; select the
     top two (tie-break: fewer moving parts / lower DDPM use, then arm order
     in the list above).
  3. If no arm satisfies (1) on both Hopper and Walker, select at most two
     arms as the strongest light-constraint counterexamples: rank by the
     minimum over Hopper/Walker mean Δ vs B, then by HC mean Δ vs B; record
     that the Phase 2 test is then a *falsification* of light-constraint
     complementarity, not a success claim.  `L_H0` and `L_H0_lcb2` are named
     in the roadmap as the expected candidates; no result-dependent third
     choice is allowed.
  4. Exactly two arms (or fewer only if an asset is missing) enter the Phase 2
     protocol; no Holdout-based arm switching.

## 2. Phase 1B — IDQL / SfBC full-episode dense1, Holdout 96–107

- Zero retraining; full IQL checkpoints (q1, q2, v, actor) loaded by
  `load_iql_full`; 3 cells (Hopper, Walker, HalfCheetah; 12 seeds ×64 resets).
- Arms: `B`, `IDQL_exp70_N32`, `IDQL_exp90_N32`, `IDQL_greedy_N32`,
  `SfBC_b0.5`, `SfBC_b2.0`, `SfBC_b5.0`; every step from `start` through the
  episode (dense1), same start/noise as Stage 13.5.  Only summary statistics
  are stored (no per-step action dump).
- Descriptive endpoints: per-task paired two-level bootstrap (20,000, seed
  13602) `arm − B`; model wins, worst seed and count of seeds < −100/< −500.
  No formal safety gate or Holm family here; this closes the baseline gap and
  tests whether short-window-safe IDQL/SfBC survives full-episode exposure.

## 3. Phase 3A — AntMaze s134 single-seed pilot / de-risking

- Assets: IQL `checkpoints/stage135_antmaze/iql_antmaze_{umaze,medium_diverse}_s134.pt`;
  data `data/stage135/antmaze_{task}/{train,val}.npz` (true-timeout split).
- Training: DDPM 50k (`diff_antmaze_{task}_s134.pt`, 16 diffusion steps,
  hidden 256, condition obs 29-D, action 8-D); plain FQE 100k and calibrated
  CQL margin α=.01 FQE 100k; `train_fqe_ensemble.py --reward-shift -1.0`,
  reward_scale 0.1, bootstrap `1 − terminals` (timeouts bootstrap), seed 134.
- **Gate 1 — FQE numerical calibration** (final logged step, both tasks):
  - Plain: finite; `val_td_rmse < 5.0`; `val_q_mean` in
    umaze [−75, −35], medium-diverse [−100, −50] (roadmap bands).
  - CQL margin .01: finite; `val_td_rmse < 5.0`; no upward Q inflation and no
    collapse, operationalised as `q_cql / q_plain ∈ [0.75, 1.05]` (both
    negative); `ood_gap > 0`.
  - If CQL fails, run 30k α∈{0.005, 0.01, 0.05} calibration on s134 (same
    actor/data) and select by the same gate; record every α tried, including
    failures.  No untested α is used for pilot claims.
- **Gate 2 — DDPM proposal sanity** (umaze s134, 64 resets):
  - Re-evaluate B; its success rate should reproduce the IQL gate (~85.9%);
    no numerical failure.
  - `R16` (16 consecutive random DDPM replacements at the same start
    distribution) must not collapse umaze below **10%** success.  If it does,
    stop and fix DDPM capacity/steps before any multi-seed spend.  Medium-
    diverse R16 and physical metrics are reported but the hard 10% threshold
    is on umaze, as stated in the roadmap.
- **Gate 3 — physical diagnostics and window scale** (s134, 64 resets):
  - Short-window arms: B, R16, F1, F16, A16, G4_true4, L16, F16s5, Burst
    (exact Stage 13.2 schedule definitions), start `U{5..24}`.
  - Dense1 arms: F_H0, L_H0, CQL_F_H0, IDQL_exp90 (plus B), every step from
    start.  Primary dense1 CQL arm uses the calibrated α that passed Gate 1.
  - Per-episode diagnostics: success, length, calls, `flip_frac` (steps with
    `up_z<0` or `z<0.30`), first flip step, `stall_frac` (unfinished episodes
    with any 100-step xy displacement <0.5), `min_goal_dist`.  Also run a
    medium-diverse mid-episode check with start `U{50..149}` for key arms
    (B, F16, F_H0, CQL_F_H0, IDQL_exp90) to avoid only testing the start turn.
  - Gate 3 is a completeness/sanity gate: all listed runs must finish, give
    finite metrics, and be saved before any Phase 3B claim; it is not a
    success/failure test of a scientific direction.
- **Decision:** all three gates PASS → write and commit
  `STAGE136_ANTMAZE_PROTOCOL.md` locking new seeds s135..s146 (n=12; minimum
  n=8 s135..s142 if GPU availability forces a reduction, fixed before any
  result) and H-AM1/2/3; then launch Phase 3B.  Any FAIL → fix the specific
  pilot component on s134 and rerun the affected gate; do not start 3B and do
  not reinterpret failed gates as positive results.

## 4. Stop-loss / scope rules

- Phase 2 MuJoCo Holdout is locked only after Phase 1A selection; it uses the
  hard 1.05× calibration check on all 24 new FQE models and a pre-registered
  Holm family.  After it finishes, MuJoCo is frozen.
- No post-hoc changes to arms, seeds, start/noise seeds, metrics, or gates.
  Any implementation bug found after a run is recorded in an errata and the
  affected numbers are retracted; fixes are logged and rerun.
- All seeds and all runs are reported; no seed removal, no arm cherry-picking.
- `hepnode2` is never used while drained; GPU concurrency ≤2 per node.

## 5. Code hashes at protocol lock

```text
99aeacd2aaf77c670176a48fb77d70d4a3f6ce2b4637ade1181106ddf462fdda  scripts/stage130/stage136_cql_complementarity.py
8d3f1153591a732687e9e007439ab1da345970bb5953e37bd98a0fa629b683f1  scripts/stage130/stage136_cql_complementarity_summary.py
7b48b4f88f1e0c31444184f006ab45a84ea381cbb2590c7dd17b7b5e0e3de0f0  scripts/stage130/stage136_idql_sfbc_dense1.py
c3692196ce492661f9c4e177ff015c4c1a98f5e5d297dd2ea00c5b31cf5ebf98  scripts/stage130/stage136_idql_dense1_summary.py
5cf9536779fd6a5bd4ad4123072e745f34d27168442e3a3bd7c6681f5a206fc0  scripts/stage130/train_fqe_ensemble.py
bfef5a1451fe6c5e82e6653f3f0f23133d856914130b4952bc2102c6756e9616  envs/antmaze.py
65e9573d7d1c98cf5becd91877990e672bf5169645d98b6a092270c2650e97bc  envs/register.py
f20e58087da76f34788ae6f3496ee86039e994325032f1e05f3c860e9fb5fa0f  scripts/stage130/make_stage136_antmaze_configs.py
```
