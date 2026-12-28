# Stage 13.1 — Repeated action selection and the option to keep the policy action

2026-12-28 · development only · 200k actors · medium · base cfee6cb · no retraining

**Repeated unrestricted maximization produced a large loss on Hopper and Walker2d across IQL and TD3+BC.** In all four settings, all six seed-level differences for 16 consecutive opportunities versus a single opportunity were negative. Allowing the original policy action to compete by estimated mean Q left most of the loss in place. A locality restriction removed most of the observed mean loss. HalfCheetah did not show this loss over the short window.

[Original protocol](STAGE131_DOSE_MATCHED_PROTOCOL.md) · [Follow-up protocol](STAGE131_DOSE_FOLLOWUP.md) · [Reproduction](STAGE131_DOSE_MATCHED_REPRO.md) · [Tables](docs/results/stage131_dose_matched/)

![Matched intervention contrasts](docs/results/stage131_dose_matched/dose_en.png)

## Design and data checks

The initial Slurm arrays 4360–4362 ran nine arms. Arrays 4420–4422 added three controls after we inspected the first batch. Both use seeds 84–89 and shared resets 650000–650063. Every cell has six models and 64 resets. The arms use the existing 32 DDPM samples and the same five-member mean FQE. There is no world-model rollout, risk filter, budgeted mixture, or RPF. F16 is a short-window intervention and differs from both full-episode dense1 and RATSB2.

All policies run unmodified up to a common start at a random step from 5 through 24. B continues the original actor. F1 uses the maximum estimated value among all proposals once. F16 uses this rule for up to 16 consecutive steps. A16 adds the original action at each opportunity and accepts a proposal only on a strict predicted gain. L chooses the best of the four proposals nearest the policy action and R takes the first unranked sample. After the scheduled window, the frozen policy resumes. The numbers in arm names are caps on opportunities. All trajectories enter the analysis regardless of early termination.

All 1,920 seed/reset cases reached the first opportunity. We checked prefix returns, first-pool hashes, shared first decisions and paired policy baseline returns. The largest absolute discrepancy from the previously recorded policy baseline is 0. The independent bootstrap implementation reproduces the F1−B and F16−F1 means and bounds to 1e-5. Estimates use paired differences and 20,000 crossed model/reset bootstrap samples, RNG 119120, pointwise percentile 95% intervals. A positive contrast favors the first arm for return. Termination differences are in percentage points. All results are exploratory, without a multiplicity adjustment.

## Primary results

| Task / policy | F1 − B | F16 − F1 [95% CI] | A16 − F16 [95% CI] | A16 − B [95% CI] |
|---|---:|---:|---:|---:|
| Hopper IQL | +11.4 | −872.3 [−1289.0, −466.8] | +23.3 [−53.3, 115.9] | −837.6 [−1243.8, −459.6] |
| Hopper TD3+BC | +47.2 | −704.4 [−954.2, −477.0] | +37.6 [−44.6, 163.1] | −619.6 [−876.9, −374.7] |
| Walker2d IQL | +21.6 | −810.7 [−1233.4, −430.5] | +33.7 [−245.4, 307.7] | −755.5 [−1179.4, −383.6] |
| Walker2d TD3+BC | −25.2 | −780.5 [−1212.1, −412.2] | −98.5 [−374.4, 157.4] | −904.2 [−1432.2, −449.6] |
| HalfCheetah IQL | −19.7 | +4.3 [−37.4, 43.8] | +13.6 [−22.7, 51.9] | −1.9 [−29.4, 29.2] |

All five single-intervention return intervals include zero. This does not establish equivalence. The earlier HalfCheetah full-episode F_H0 gain of +937.5 cannot be inferred from the early 16-step window, which had F16−B = −15.5 [−55.5, 21.2].

### When is the loss observed?

| Task / policy | F16 − F1 length (steps) | Termination difference [95% CI] | Within first 100 steps after first opportunity |
|---|---:|---:|---:|
| Hopper IQL | −238.5 | +25.5 [8.6, 42.2] | +16.9 |
| Hopper TD3+BC | −189.3 | +19.8 [9.9, 29.2] | +15.9 |
| Walker2d IQL | −110.1 | +15.1 [9.4, 21.4] | +1.8 |
| Walker2d TD3+BC | −108.7 | +14.1 [7.3, 21.6] | +4.4 |
| HalfCheetah IQL | 0 | 0 [0, 0] | 0 |

Walker2d shows a much larger cumulative termination difference than its early difference. A one-step done predictor can miss delayed risk. The timing alone does not identify why the controller failed. Task differences do not establish a causal effect of the termination rule.

### How often can the original action win?

For Hopper IQL and TD3+BC the best proposal has a predicted positive Q difference on **383/384** first decisions in each cell. For Walker2d the counts are 375/384 and 372/384. A16 accepts about 14.8–15.2 actions per trajectory across these four cells. On the common first state, 195/383, 200/383, 219/375 and 260/372 of those positive predictions respectively correspond to a negative realized paired discounted difference when only the first action changes. These are single-trajectory realized outcomes, not estimates of conditional expected Q error for each state.

A secondary exact reconstruction chooses F1 on first-state Q improvement and B otherwise. A16 minus this optional single action is −848.9, −666.8, −775.9 and −886.8 in the four cells, all upper bounds below zero. This reconstruction uses existing trajectories, with no additional independent observations.

### Which selection rules matter?

| Task / policy | L16 − F16 [95% CI] | L16 − B | F16 − R16 | F16 − stride-five F16 |
|---|---:|---:|---:|---:|
| Hopper IQL | +844.5 [446.3, 1265.6] | −16.4 | −924.5 | −653.7 |
| Hopper TD3+BC | +684.5 [457.1, 932.7] | +27.3 | −658.0 | −376.8 |
| Walker2d IQL | +787.8 [356.5, 1231.1] | −1.3 | +56.2 | −770.5 |
| Walker2d TD3+BC | +744.7 [368.3, 1190.8] | −61.0 | +63.8 | −768.8 |
| HalfCheetah IQL | +9.7 [−25.5, 46.1] | −5.8 | +95.8 | −15.4 |

Hopper's loss is larger under global Q ranking than with unranked proposals. Walker2d also loses substantially with unranked actions (R16−B = −845.3 and −869.4), so attributing all failures to the Q maximizer would be misleading. All five L16−B intervals include zero. The stride-five comparison changes spacing and window length together.

## Follow-up with equal candidate count and equal scheduled window

The three additional arms were chosen **after** reviewing the primary data. Each generates 32 proposals per search. G4 scores the first four in generation order for selection. U4 takes the first emitted proposal among the nearest four without ranking by Q. Burst schedules two blocks of eight at offsets 0–7 and 68–75. It shares the 0–75 span and the 16-opportunity cap with stride five. All actions from the first eight Burst opportunities were checked against F16. The table shows mean return differences with pointwise 95% intervals.

| Task / policy | First 4 vs all 32 (G4 − F16) | Nearest 4 vs first 4 (L16 − G4) | Two blocks vs stride five |
|---|---:|---:|---:|
| Hopper IQL | +786.9 [423.9, 1172.3] | +57.6 [−85.9, 220.0] | +23.3 [−346.9, 391.1] |
| Hopper TD3+BC | +583.8 [347.0, 842.0] | +100.7 [−34.9, 251.2] | +57.6 [−381.2, 465.0] |
| Walker2d IQL | +549.8 [162.9, 974.6] | +238.0 [57.2, 468.1] | −596.8 [−945.8, −281.1] |
| Walker2d TD3+BC | +596.4 [150.5, 1066.5] | +148.3 [−38.3, 383.4] | −779.6 [−1181.6, −415.7] |
| HalfCheetah IQL | −20.6 [−63.9, 22.2] | +30.3 [−5.2, 70.7] | −12.6 [−46.2, 24.1] |

**Candidate count matters even without a distance filter.** In all four Hopper/Walker2d cells, restricting the maximization to the first four generated proposals recovers much of the loss. All 32 proposals were still generated and scored by the implementation, so this is a change in eligibility with no measured compute saving. Selecting by proximity on top of the count restriction has a clear positive interval only for Walker2d IQL. The L16−U4 intervals include zero for every cell. A claim that good Q rankings inside the local set drive the recovery is premature.

**The timing effect is task-dependent.** Walker2d loses return with two compact blocks compared with a uniform schedule of equal span and planned count. Hopper has wide intervals around small positive point estimates. Window matching leaves differences in visited states, and early termination can reduce actual exposure. The comparison does not isolate a universal per-action hazard.

The first batch contains 17,280 new trajectories and the follow-up 5,760. No old results, smoke tests or analytically derived A1 cases are included in this total.

## Re-analysis of existing records

We also matched runs already on hep0 by task, model and reset. These older trajectories are not part of the new episode count. Details by model are in [previous_paired.csv](docs/results/stage131_dose_matched/previous_paired.csv).

- Hopper E4, RATSB2 with search beta 0.6. Dense1 minus standard is +201.0 [38.5, 396.7] at 12k steps and −72.3 [−214.5, 44.2] at 200k. The paired difference of differences is +273.3 [104.7, 453.5], positive in 6/6 seeds. This is training stage by protocol, with the window and cooldown timing also varying by protocol.
- Hopper E5, 200k dense1. Anchor fallback minus local fallback is +92.7 [−9.0, 215.1]. The earlier interpretation of a decisive anchor fallback effect is too strong.
- Hopper RPF, 200k dense1. The joint independent-target/prior variant minus the original ensemble is −393.6 [−682.6, −121.0]. The two changes cannot be attributed separately.
- HalfCheetah E3, 200k dense1. Unlimited mixed search minus TR32 is +81.9 [51.4, 109.3]. The positive signal survives without DDPM, but the unlimited mixture still exceeds TR32 under the logged settings.
- On the old weak MR actors, Hopper F_H0−B is +36.4 [−173.3, 259.6] and F_H2−B is +28.4 [−97.7, 145.3]. Walker2d F_H0−B is +1046.1 [−66.2, 2120.8] and F_H2−B is −769.7 [−1510.9, −96.1]. Walker2d F_H2−F_H0 is −1815.8 [−2401.1, −1267.6], 0/6 positive. This comparison uses the legacy MR actors. It does not transfer to reference-style extraction without a new matched evaluation.

## Scope

These experiments support a conditional downside from successive global selections in two termination-prone tasks. They do not establish a positive-gain algorithm or a universal rule about diffusion. The next independent check should fix one locality comparison and one harm endpoint before any new seed is examined, retaining the same policy and proposal budgets. No holdout was evaluated or tuned here.
