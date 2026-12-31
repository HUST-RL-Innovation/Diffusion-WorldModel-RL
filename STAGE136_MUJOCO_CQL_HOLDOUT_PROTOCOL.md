# Stage 13.6 Phase 2 protocol — MuJoCo 12-seed Holdout CQL + selected structural arms

Locked 2026-12-31 20:18 CST, branch `stage13.6-ccfa` (dev selection committed
in `c3ce84f`; family hash below), **after Phase 1A dev results and Phase 1B
Hopper/Walker dense1, but before any Phase 2 Holdout evaluation result was
read**.  At lock: 3 of 24 new Holdout FQE jobs were running and 21 pending; no
Holdout short or dense1 evaluation had been launched.  Phase 1B HalfCheetah
was still running.  No Holdout selection or tuning is allowed after this lock.

## 1. Phase 1A dev result and pre-registered selection

Phase 1A: dev seeds 84–89, 3 tasks ×64 starts, full-episode dense1, calibrated
CQL `margin 0.01` vs plain FQE, 8 structural arms; paired two-level bootstrap
20,000.  Complete table in
`docs/results/stage136_cql_complementarity/cql_complementarity.csv`.

CQL `margin 0.01`, Δ vs B (mean; worst single-seed mean in parentheses):

| task | F_H0 | G4_H0 | L_H0 | F_H0_s5 | A_H0_lcb2 | L_H0_lcb2 | TR16 | RATSB2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hopper | −1657.7 | −1514.7 | +103.4 (−521.8) | **+203.4** (−188.1) | −1288.8 | **+237.1** (−139.8) | +163.4 (−3.0) | +184.1 (−20.5) |
| Walker | −4728.3 | −3951.2 | −364.3 (−602.5) | **−14.1** (−186.2) | −3627.0 | **−44.1** (−160.2) | +26.7 (−15.0) | +26.5 (−31.4) |
| HalfCheetah | +1131.8 | −159.5 | +579.6 | **+346.9** | +951.7 | **+529.5** | +151.1 | +112.7 |

Selection rule (pre-registered in `STAGE136_PROTOCOL.md` §1): safe-eligible =
Hopper and Walker mean Δ vs B > −100 and no individual seed mean Δ vs B < −500;
safe-eligible arms ranked by HalfCheetah Δ vs B.  Safe-eligible:
`L_H0_lcb2` (HC +529.5), `F_H0_s5` (HC +346.9), `TR16` (HC +151.1), `RATSB2`
(HC +112.7).  **Selected: `CQL + L_H0_lcb2` and `CQL + F_H0_s5`.**
`mode = A_safe_complementarity`.

Key complementarity nuance: on HalfCheetah these arms are already strong with
plain FQE (`L_H0_lcb2` +544.0, `F_H0_s5` +323.4); CQL−plain is small/neutral
there (−14.5 / +23.4).  The CQL contribution is concentrated in Hopper/Walker
safety: plain `F_H0_s5` is −1819.2 on Hopper and plain `L_H0_lcb2` is −674.1;
adding calibrated CQL moves them to +203.4 and +237.1.  Calibrated CQL alone
(`F_H0`), CQL+G4, CQL+L_H0 and CQL+A_H0_lcb2 remain unsafe; full dense1
requires more than either CQL or a single light structure alone.

## 2. Assets and mandatory FQE calibration gate

- Plain Holdout FQEs (existing): Hopper/Walker
  `checkpoints/stage130_ens_holdout/`, HalfCheetah
  `checkpoints/stage132_holdout_hc_ens/`; actors/diff/world:
  `stage130_holdout`, `stage132_holdout_hc`.
- New CQL `margin 0.01` Holdout FQEs: 24 models
  `checkpoints/stage136_cql/margin_a0.01/fqe_{walker,halfcheetah}_s{96..107}.pt`
  (100k steps, α=.01, 5 critics, independent targets, same recipe as dev).
  Hopper Holdout CQL models (12) are the Stage 13.5 calibrated checkpoints
  copied from `checkpoints/stage135_cql/margin_a0.01/`; they are not retrained.
- **Calibration gate (before any Holdout evaluation):** for each of the 24 new
  models, final `val_q_mean ≤ 1.05 × plain val_q_mean`, `val_td_rmse ≤ 15.0`,
  `ood_gap > 0`, all finite.  All 24 must pass.  Hopper's 12 existing models
  are also checked and reported descriptively (not a new training gate).
  Script: `stage136_holdout_fqe_calib.py`; if a model fails, stop evaluation
  and record an erratum; do not select around it.

## 3. Holdout evaluation design

- Seeds 96–107 (12 unseen), 64 starts `650000–650063`, start `U{5..24}`
  (`default_rng([114, reset])`), noise `default_rng([seed, reset])`; horizon
  1000; identical resets/starts/noise across arms and FQE tags.
- **Short-window (all 3 tasks, 144 shards):** arms `B`, `F16_mean`, `F16_minQ`,
  `F16_lcb2`, `A16_lcb2`, `F16_soft`; 16 consecutive takeover steps; plain vs
  CQL FQE.  Script `stage136_cql_holdout_short_eval.py`.
- **Dense1 (all 3 tasks, 144 shards):** arms `B`, `F_H0`, `L_H0_lcb2`,
  `F_H0_s5`; full-episode interventions from start; both plain and CQL FQE.
  Script `stage136_cql_holdout_dense1.py` (reuses Phase 1A `run_arm`; the
  Phase 1A script hash is unchanged).
- All 12 seeds and all arms are included; no model/seed removal.

## 4. Pre-registered primary family and inferential rule

Two-level paired bootstrap (resample 12 models and 64 resets, 20,000
replicates; seed 13604 short / 13605 dense; two-sided percentile 95% CIs;
two-sided bootstrap p-value = 2×min(P(boot≤0), P(boot≥0)), floor 1/20000).
Holm-Bonferroni step-down across the **18-test family**, α=.05, applied by
`stage136_holm_apply.py` to the family file whose SHA-256 is locked below.

| family block | contrast | tasks | tests |
| :--- | :--- | :--- | ---: |
| short, `F16_mean` | CQL − plain | Hopper, Walker, HalfCheetah | 3 |
| dense1, `F_H0` | CQL − plain | Hopper, Walker, HalfCheetah | 3 |
| dense1, `L_H0_lcb2` vs CQL `F_H0` | arm − CQL F_H0 | Hopper, Walker, HalfCheetah | 3 |
| dense1, `F_H0_s5` vs CQL `F_H0` | arm − CQL F_H0 | Hopper, Walker, HalfCheetah | 3 |
| dense1, CQL `L_H0_lcb2` | vs B | Hopper, Walker, HalfCheetah | 3 |
| dense1, CQL `F_H0_s5` | vs B | Hopper, Walker, HalfCheetah | 3 |

Family JSON: `STAGE136_MUJOCO_CQL_HOLDOUT_FAMILY.json`, SHA-256
`0dbe5a15dbadb9cf73115bb4af3ebf63394db65308efeb0258f23af7ccd13137`.
No extra tests enter the Holm family; all other rows are descriptive (same
bootstrap CIs, no multiplicity claim).

## 5. Decision / safety criteria (fixed before Holdout read)

- **Termination tasks (Hopper, Walker):** a CQL+structural arm is described as
  *safe* only if its mean Δ vs B > −100 and no seed mean Δ vs B < −500.  A
  CQL safety claim additionally requires the short-window `F16_mean` CQL−plain
  contrast to be Holm-positive (calibrated CQL removes collapse) and no
  Holdout reversal of the dev safety pattern.
- **HalfCheetah:** a positive non-termination claim for a selected arm
  requires the lower 95% CI of `CQL+arm − B` to be > 0 (and Holm significance
  if it is claimed as a confirmatory family result); otherwise report only
  descriptive gains and do not call it a Holdout positive.
- **Complementarity:** claim support for `CQL+arm` over `CQL F_H0` only when
  the `arm − CQL F_H0` family row is Holm-significant with positive point
  estimate; otherwise report the point estimates and CIs without claiming
  confirmatory superiority.
- Any calibration failure, missing shard, or code hash change invalidates the
  affected confirmatory read; record in an erratum and treat reruns as
  exploratory.  MuJoCo is frozen after this Holdout analysis.

## 6. Code and artifact hashes at lock

```text
0dbe5a15dbadb9cf73115bb4af3ebf63394db65308efeb0258f23af7ccd13137  STAGE136_MUJOCO_CQL_HOLDOUT_FAMILY.json
99aeacd2aaf77c670176a48fb77d70d4a3f6ce2b4637ade1181106ddf462fdda  scripts/stage130/stage136_cql_complementarity.py
dca940fe591c0d6202a29594cd6f8fe4fe991c0aa17ac8fffc10d4ebc03290bf  scripts/stage130/stage136_cql_holdout_dense1.py
7e0335145bffa754698586aba7d689dd25073fa3445565f33835ab69903b8139  scripts/stage130/stage136_cql_holdout_dense1_summary.py
d5be0d61b816be4bd90ec6fcbcda25369cdae9408253f0a2f6b688185893c7ff  scripts/stage130/stage136_cql_holdout_short_eval.py
c0ac65c8da6e64bc1b5c078f8c858258e6d6b8c3cb6c80cdb53785df7e9925ce  scripts/stage130/stage136_cql_holdout_short_summary.py
8ce7e6e373f74617cc116d155eff230794c58dcab0b2670102afa1407829174b  scripts/stage130/stage136_holm_apply.py
a805e007c8028a5bde4b48cc17207f83f60a8147cabb1392906cfd5f8a72ac39  scripts/stage130/stage136_select_arms.py
212dd6ced9b1879a8b135d7aa8a7a336a7e0ade9052374d604adf66b38855b30  scripts/stage130/stage136_holdout_fqe_calib.py
5fb848e9169ebf9ac083543e9b0d0e82dd42c309c99902741f72427ebbd377fa  scripts/stage130/stage136_cql_fqe_holdout.sbatch
5cf9536779fd6a5bd4ad4123072e745f34d27168442e3a3bd7c6681f5a206fc0  scripts/stage130/train_fqe_ensemble.py
```
