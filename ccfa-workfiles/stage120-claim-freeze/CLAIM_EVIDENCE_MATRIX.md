# Stage 12.0 Claim / Evidence Matrix

**Frozen on:** 2026-12-16, after the corrected crossed evaluation.  
**Rule:** a claim changes only with a new pre-specified experiment or a verified correction. No result here may be promoted beyond its interval and scope. The original, pre-correction estimates remain in the analysis archive and are not used for the main tables.

## Paper thesis

> Offline controllers from the same recipe differ in which search range they need. Matching a local or full-pool range to each model is identifiable and replicates on new training seeds; the matching contrast is concentrated in later decisions. Under a finite calibration budget, however, the current lower-budget selector does not deliver a clear net deployment gain, and independent re-scoring does not produce a different range decision.

**Contribution type:** empirical/diagnostic study. Not a method paper and not a claim of a new general mechanism.

## Frozen claims

### C1 — Model-dependent search range is identifiable and replicates on new models

Primary test: LF32 − ShuffleLF32; per-model L/F choice from calibration; Shuffle preserves batch-level L/F frequencies and evaluates the complete 128-start deployment grid.

| Task | New-seed estimate | 95% CI | Old-seed estimate |
|---|---:|---:|---:|
| Hopper | **+203.69** | **[122.85, 267.05]** | +196.06 |
| Walker2d | **+56.43** | **[13.64, 106.69]** | +54.78 |

- New seeds 60–83, 24 models/task, 8 calibration batches, 128 deployment starts.
- Model-level direction: Hopper 15/24 positive F−L; Walker 3/24.
- Delete-one model: Hopper +187.57 to +214.94; Walker +37.79 to +61.95.
- LF32−T (prespecified fixed reference): Hopper +85.84 [32.45, 151.62]; Walker −13.15 [−50.22, 28.11]. Not the primary test.
- Net LF32−T after 64 calibration and 128 deployment episodes: Hopper +6.87 [−59.21, 79.42]; Walker −67.75 [−101.96, −26.76]. Exploratory cost analysis, not multiple-comparison adjusted.
- Matching can be positive while a fixed range remains competitive; these are different questions.

### C2 — Low-budget M8 deployment value is not established

M8 secondary family, corrected crossed analysis, 8 comparisons per task with Bonferroni correction. T = Hopper F, Walker L.

| Contrast | Hopper | Walker2d |
|---|---:|---:|
| M8 − B | +633.60 [328.91, 987.75] | +36.98 [-86.93, 175.32] |
| M8 − L | +376.96 [128.67, 671.90] | +37.21 [-104.65, 200.77] |
| M8 − F | +58.27 [-28.20, 161.07] | +379.73 [158.20, 639.55] |
| M8 − P4 | +174.36 [47.80, 312.32] | +333.28 [132.53, 568.02] |
| M8 − Pool8 | +58.27 [-27.96, 179.27] | +37.01 [-83.12, 150.01] |
| M8 − ShuffleM8 | +213.13 [97.91, 319.22] | **+101.34 [18.63, 192.86]** |
| M8 − LF12 | -2.04 [-30.13, 29.79] | +77.86 [-45.56, 243.16] |
| NetM8 − T | +0.92 [-94.04, 112.92] | +16.24 [-109.57, 164.96] |

- Hopper: M8 beats B/L/P4/ShuffleM8; not F/Pool8/LF12; net includes zero.
- Walker: M8 beats F/P4 and its own frequency-preserving shuffle; B/L/Pool8/LF12/net include zero.
- No clear net deployment gain; no evidence for evaluating B at equal budget.
- Do not write "M8 is proven no better" or "M8 is a validated deployment method"; write "no clear net gain".

### C3 — The matching contrast is concentrated in later decisions

Weighted by the actual LF32 choices; 20,000 paired bootstrap over models, batches and starts.

| Study | first | later | interaction | total |
|---|---:|---:|---:|---:|
| X01 old Hopper 52–59 | -5.57 [-33.05, 21.34] | **+201.63 [49.98, 310.69]** | +14.97 [-39.47, 80.41] | +196.06 [46.59, 308.90] |
| X02-A new Hopper 60–83, 4-batch | +3.51 [-9.95, 17.36] | **+209.73 [117.95, 282.67]** | -2.03 [-27.48, 23.08] | +213.23 [120.38, 287.94] |
| X02-A same 64 starts, all 8 batches | +3.50 [-10.04, 17.37] | **+213.70 [128.09, 282.57]** | -0.41 [-26.39, 24.65] | +217.20 [130.58, 288.01] |

- X01 uses the corrected two-way LF32 weights. X02-A is a 64-start new-model subset, not an exact decomposition of the 128-start primary test.
- First and interaction intervals include zero; later is positive.
- Exposure: one first opportunity vs up to fifteen later opportunities. This is an aggregate effect; it does not identify per-decision strength, prove the first decision is ineffective, prove late beats early, or establish error accumulation.
- X02-B (appendix, old models, 11 arms): FL4 mean 827.4 (not 828.4); F0 813.6, FL8 925.2, FL15 1040.4; L0 789.0, LF4 889.0, LF8 987.9, LF15 1071.3. Spacing 8 spaced vs 8 consecutive +18.0 [-46.8, 109.9]. Exploratory dose, not complete monotonic law.
- The F−P4 and P4−L components (Hopper +92.13/+111.57; Walker +35.07/+21.35) are algebraic decompositions of the same contrast, not separate causal effects.

### C4 — Component and negative boundaries

- **Hopper role separation:** E stable on F−L, F−P4, P4−L; Q stable on F−L, P4−L; H, C, E×H, C×Q not stable. E includes pre-first state distribution.
- **Walker role separation:** only E on F−L stable; Q not. Q is Hopper-only, not cross-task.
- **R04/P2 W′/Q′ re-scoring:** Hopper 8/8 choose F; both old deployment grids matched−shuffle = 0; old-group gate fails. This does not establish that failure is caused by scorer correlation; it only establishes that this rule does not produce a different choice.
- **P0:** FQE-seed disagreement and branch regret rise with K (pairwise agreement 0.520→0.234; regret 0.028→0.116), but closed-loop return improves K4→K8→K16 and K32 is not below K4. The candidate-set oracle changes with K; the regret increase cannot be read as the selected action becoming worse. The full disagreement→regret→loss chain is not established.
- **Earlier candidate scaling:** Pendulum/Lunar/Walker context only; no universal law.

### C5 — Do not claim

- Universal "more search hurts" or "more search helps".
- A new planner or validated adaptive selector; M8 has no clear net gain and W′/Q′ failed.
- Q as a cross-task mechanism.
- First decision as the cause; first effects are near zero but not proven absent.
- Per-decision causal strength from unequal exposures.
- That matching is deployable without paying calibration cost; Walker's net LF32 cost is negative.
- Value-estimation error as the sole driver.
- Extrapolation to real robots, new environments, other algorithms, or all training seeds.

## Evidence map

| Claim | Primary files |
|---|---|
| C1 | `docs/results/stage120_correction/{deployment,lf32_net_exploratory,leave_one}.csv`; `STAGE120_R05_R08_RESULTS.md` |
| C2 | `deployment.csv`; `STAGE120_R05_R08_RESULTS.md` |
| C3 | `docs/results/stage120_correction/{crossover,dose}.csv`; `STAGE120_X01_RESULTS.md`, `STAGE120_X02_RESULTS.md` |
| C4 | `STAGE119_RESULTS.md`, `STAGE119_WALKER_RESULTS.md`, `STAGE119_R04_RESULTS.md`, `STAGE119_P0_RESULTS.md` |
| correction | `docs/results/stage120_correction/论文就绪判断.md`, `manuscript_notes.md` |

## Paper structure

Title: **Matching Search Range to Offline Controllers Under a Calibration Budget**

1. Introduction: matching value vs deployment cost.
2. Related work: candidate selection, short-horizon scoring, offline RL.
3. Setting: frozen planner; new-seed replication; cross-grid statistics; analysis correction.
4. C1: matching, fixed reference, cost, decomposition.
5. Mechanism: first/later crossover; X02-B dose in appendix.
6. C2: M8 deployment value (negative).
7. Boundaries: roles, W′/Q′, P0, old context.
8. Discussion and limitations.
9. Conclusion.
Appendix A: X02-B.
