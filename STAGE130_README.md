# Stage 13.0 — Gate 1 reality check

Branch: `stage13.0-gate1` (based on `stage12.0-calibration-budget`).  
Goal: test whether the Stage 12.0 model-dependent search-range phenomenon survives
converged training, a Twin-Q FQE, a WM termination head, and denser search; and
decide the Gate 1 branch from the roadmap.

## Read first

- [STAGE130_ROADMAP_STATUS.md](STAGE130_ROADMAP_STATUS.md) — phase checklist, job IDs, Gate 1 status.
- [STAGE130_P0_RESULTS.md](STAGE130_P0_RESULTS.md) — P0-1 shard survival diagnostics and P0-2 equal-exposure front/back result.
- [STAGE130_GATE1_PROTOCOL.md](STAGE130_GATE1_PROTOCOL.md) — pre-registered Gate 1 rubric.
- [STAGE130_P1_RESULTS.md](STAGE130_P1_RESULTS.md) — Gate 1 result (FAIL; Phase 2B).
- [STAGE130_P2B_RESULTS.md](STAGE130_P2B_RESULTS.md) — root-cause ablation (training steps).
- [STAGE130_P2B2_RESULTS.md](STAGE130_P2B2_RESULTS.md) — anchor/scorer/horizon mechanism decomposition.
- [STAGE130_P3B1_RESULTS.md](STAGE130_P3B1_RESULTS.md) — anchor-gated repair and provisional Gate 2.
- [STAGE130_DOSE_RESULTS.md](STAGE130_DOSE_RESULTS.md) — 12k–200k convergence dose–response.
- [STAGE130_GATE2_PROTOCOL.md](STAGE130_GATE2_PROTOCOL.md) — pre-registered holdout 96–107 Gate 2 criteria.
- [STAGE130_GATE2_RESULTS.md](STAGE130_GATE2_RESULTS.md) — holdout 96–107 result: Gate 2 PASS (safety).
- [STAGE130_RATS_STAGE1_PROTOCOL.md](STAGE130_RATS_STAGE1_PROTOCOL.md) — pre-registered RATS Stage 1 predictions/criteria.
- [STAGE130_RATS_STAGE1_RESULTS.md](STAGE130_RATS_STAGE1_RESULTS.md) — RATS/TR/DDPM Stage 1 results (core not passed; TR solves dense1).
- [STAGE130_GATE3_PROTOCOL.md](STAGE130_GATE3_PROTOCOL.md) — pre-registered RATSB2 holdout 96–107 Gate 3 criteria.
- [STAGE130_GATE3_RESULTS.md](STAGE130_GATE3_RESULTS.md) — RATSB2 holdout 96–107: Gate 3 SAFETY-ONLY.
- [STAGE130_STAGE2_MR_PROTOCOL.md](STAGE130_STAGE2_MR_PROTOCOL.md) — medium-replay Phase 3B-2 dev protocol.
- [STAGE130_STAGE2_MR_RESULTS.md](STAGE130_STAGE2_MR_RESULTS.md) — RATSB2 medium-replay dev results.
- [STAGE130_STAGE2_HC_PROTOCOL.md](STAGE130_STAGE2_HC_PROTOCOL.md) — HalfCheetah dev protocol.
- [STAGE130_STAGE2_HC_RESULTS.md](STAGE130_STAGE2_HC_RESULTS.md) — HalfCheetah RATSB2 dense1 positive result.
- [STAGE130_STAGE2_TD3_PROTOCOL.md](STAGE130_STAGE2_TD3_PROTOCOL.md) — TD3+BC dev protocol.
- [STAGE130_STAGE2_TD3_RESULTS.md](STAGE130_STAGE2_TD3_RESULTS.md) — TD3+BC cross-algorithm RATSB2 results.
- [STAGE131_E1_E6_PROTOCOL.md](STAGE131_E1_E6_PROTOCOL.md) — pre-registered necessity controls.
- [STAGE131_E1_E6_RESULTS.md](STAGE131_E1_E6_RESULTS.md) — E1–E6: HC/Walker TR-only vs DDPM/budget, Hopper 12k/dense1, fallback.
- [STAGE131_MR_2X2_PROTOCOL.md](STAGE131_MR_2X2_PROTOCOL.md) — medium-replay split/IQL 2×2 protocol.
- [STAGE131_MR_2X2_RESULTS.md](STAGE131_MR_2X2_RESULTS.md) — Hopper MR 2×2 single-seed diagnostic.
- [STAGE131_BASELINES_RESULTS.md](STAGE131_BASELINES_RESULTS.md) — HC dense1 F_H2/F_H0/L_H2 baselines.
- [STAGE131_TD3_BASELINES_RESULTS.md](STAGE131_TD3_BASELINES_RESULTS.md) — TD3+BC dense1 unconstrained baselines.
- [STAGE131_RPF_PROTOCOL.md](STAGE131_RPF_PROTOCOL.md) — independent-target + RPF FQE protocol.
- [STAGE131_RPF_RESULTS.md](STAGE131_RPF_RESULTS.md) — RPF negative diagnostic (no Z fix; dense1 worse).
- [STAGE131_MR_REF_IQL_RESULTS.md](STAGE131_MR_REF_IQL_RESULTS.md) — reference-IQL extraction raises Hopper MR B to ~2032.
- [STAGE131_MR_BASELINES_RESULTS.md](STAGE131_MR_BASELINES_RESULTS.md) — MR dense1 F_H0/F_H2 baselines (provisional weak actor).
- [STAGE132_HOLDOUT_PROTOCOL.md](STAGE132_HOLDOUT_PROTOCOL.md) — pre-registered Stage 13.2 holdout endpoints.
- [STAGE132_HOLDOUT_RESULTS_A1.md](STAGE132_HOLDOUT_RESULTS_A1.md) — 96–107 holdout: 8/10 causal endpoints Holm-significant.
- [STAGE132_A2_RESULTS.md](STAGE132_A2_RESULTS.md) — A2 missing dense1 baseline cells (L_H0/L_H2/F_H2).
- [STAGE132_A3_RESULTS.md](STAGE132_A3_RESULTS.md) — counterfactual no-termination: Hopper attenuation vs Walker physical component.
- [STAGE132_B2_RESULTS.md](STAGE132_B2_RESULTS.md) — Kostrikov-IQL gate: Hopper 1476 / Walker 2383 → KILL MR main branch.
- [STAGE132_B1_RESULTS.md](STAGE132_B1_RESULTS.md) — true-frozen RPF/independent-batch gate → KILL RPF line.
- [STAGE132_GATE4B_PROTOCOL.md](STAGE132_GATE4B_PROTOCOL.md) — frozen 5-cell Gate 4B protocol and HR-Search definition.
- [STAGE132_GATE4B_DATA.md](STAGE132_GATE4B_DATA.md) — offline h_data values for HR-Search routing.
- [STAGE132_GATE4B_12K_RESULTS.md](STAGE132_GATE4B_12K_RESULTS.md) — 12k IQL holdout TR16 dense1 (partial Phase C).
- [STAGE132_GATE4B_TD3_RESULTS.md](STAGE132_GATE4B_TD3_RESULTS.md) — TD3 Holdout dense1 HR-Search (Hopper +172.6).
- [STAGE132_GATE4B_HR_RESULTS.md](STAGE132_GATE4B_HR_RESULTS.md) — 5-cell Family B HR-Search: HC significant; safety pass, termination cells ns after Holm.
- [STAGE132_GATE4B_FAMILY_A_RESULTS.md](STAGE132_GATE4B_FAMILY_A_RESULTS.md) — 5-cell Family A causal matrix: 16/25 endpoints Holm-significant.
- [STAGE133_SCORER_PROTOCOL.md](STAGE133_SCORER_PROTOCOL.md) — Stage 13.3 Step 1.1 pessimism/soft-scoring protocol.
- [STAGE133_SCORER_RESULTS.md](STAGE133_SCORER_RESULTS.md) — Step 1.1: pessimistic/soft scoring reduces but does not remove Walker collapse; IQL-Q worst.
- [STAGE133_DYNAMICS_RESULTS.md](STAGE133_DYNAMICS_RESULTS.md) — Step 1.3 per-step survival/posture and first-decision overestimation.
- [STAGE133_BASELINES_RESULTS.md](STAGE133_BASELINES_RESULTS.md) — Step 1.2 Holdout dense1 baseline alignment across 5 cells.
- [STAGE133_12K_RESULTS.md](STAGE133_12K_RESULTS.md) — Step 1.2 12k Holdout RATSB2/F_H0 checks.
- [STAGE133_PHASE1_SUMMARY.md](STAGE133_PHASE1_SUMMARY.md) — Phase 1 synthesis, honest boundary and route A/B request.
- [STAGE134_PHASE2_PROTOCOL.md](STAGE134_PHASE2_PROTOCOL.md) — Route B Phase 2 protocol (CQL + AntMaze).
- [STAGE134_PHASE2_PROTOCOL_ERRATA.md](STAGE134_PHASE2_PROTOCOL_ERRATA.md) — post-hoc corrections: D4RL obs/env compatibility and dataset episode counts.
- [STAGE134_CQL_PILOT_RESULTS.md](STAGE134_CQL_PILOT_RESULTS.md) — CQL alpha pilot: Hopper F16 collapse eliminated for α=0.1/1/5; α=0.1 selected.
- [STAGE134_CQL_CONFIRM_RESULTS.md](STAGE134_CQL_CONFIRM_RESULTS.md) — CQL α=0.1 6-seed dev confirmation (no Hopper collapse).
- [STAGE134_CQL_HOLDOUT_RESULTS.md](STAGE134_CQL_HOLDOUT_RESULTS.md) — CQL α=0.1 Hopper Holdout: plain F16 −719.5 → +50.4; CQL−plain +769.9.
- [STAGE134_ANTMAZE_GATE_RESULTS.md](STAGE134_ANTMAZE_GATE_RESULTS.md) — validated D4RL-compatible IQL gate FAILS (umaze 62.5%, medium-diverse 0%).
- [STAGE134_CQL_TRADEOFF_RESULTS.md](STAGE134_CQL_TRADEOFF_RESULTS.md) — CQL α=.1 Walker/HC dev tradeoff: Walker mitigated, HC short-window return reduced.
- [STAGE134_CQL_DENSE1_RESULTS.md](STAGE134_CQL_DENSE1_RESULTS.md) — CQL dense1: Hopper still collapses; HC positive scaling destroyed.
- [STAGE134_PHASE2_SUMMARY.md](STAGE134_PHASE2_SUMMARY.md) — final Phase 2 synthesis: Hopper short-window CQL safety, severe dense1/tradeoff costs, failed AntMaze gate.
- [STAGE135_ERRATA_AND_AUDIT.md](STAGE135_ERRATA_AND_AUDIT.md) — Stage 13.4 CQL raw-Q/upward-inflation bug and F16_iqlQ random-Q bug; retracted results.
- [STAGE135_CQL_CALIBRATION_RESULTS.md](STAGE135_CQL_CALIBRATION_RESULTS.md) — fixed scaled-space CQL calibration; selected margin 0.01 and cql_h 0.02.
- [STAGE135_CQL_FIX_RESULTS.md](STAGE135_CQL_FIX_RESULTS.md) — calibrated CQL 3-task dev/Holdout frontier and dense1 tradeoff (final numbers).
- [STAGE135_IDQL_SFBC_RESULTS.md](STAGE135_IDQL_SFBC_RESULTS.md) — correct full-IQL IDQL/SfBC Holdout baselines; old random-Q F16_iqlQ retracted.
- [STAGE135_TRACE_RESULTS.md](STAGE135_TRACE_RESULTS.md) — full-horizon Hopper/Walker survival/posture traces; Walker onset ~k=100–200.
- [STAGE135_ANTMAZE_1SHOT_RESULTS.md](STAGE135_ANTMAZE_1SHOT_RESULTS.md) — AntMaze 1-shot gate **PASS** (umaze 85.9%, medium-diverse 71.9%).
- [STAGE135_PHASE_SUMMARY.md](STAGE135_PHASE_SUMMARY.md) — final Stage 13.5 synthesis and CCF-A next-step handoff.
- [STAGE136_PROTOCOL.md](STAGE136_PROTOCOL.md) — Stage 13.6 Phase 1A/1B and AntMaze 3A pilot protocol.
- [STAGE136_PHASE1_RESULTS.md](STAGE136_PHASE1_RESULTS.md) — CQL × structure complementarity and IDQL/SfBC dense1 results.
- [STAGE136_MUJOCO_CQL_HOLDOUT_PROTOCOL.md](STAGE136_MUJOCO_CQL_HOLDOUT_PROTOCOL.md) — locked 3-task 12-seed Holdout protocol and 18-test Holm family.
- [STAGE136_ANTMAZE_PILOT_RESULTS.md](STAGE136_ANTMAZE_PILOT_RESULTS.md) — AntMaze s134 pilot: Gates 1–3 PASS; dense1 stalling collapse.
- [STAGE136_ANTMAZE_PILOT_ERRATA.md](STAGE136_ANTMAZE_PILOT_ERRATA.md) — 100k FQE failure/15k fix, checkpoint reproducibility, probe truncation notes.
- [STAGE136_ANTMAZE_PROTOCOL.md](STAGE136_ANTMAZE_PROTOCOL.md) and [addendum](STAGE136_ANTMAZE_PROTOCOL_ADDENDUM.md) — locked 3B unseen-seed protocol (s135–s142, 18-test family).
- [STAGE136_PHASE2_RESULTS.md](STAGE136_PHASE2_RESULTS.md) — 3-task 12-seed Holdout: CQL short-window + structural dense1, 16/18 Holm-significant.
- [STAGE136_PHASE_SUMMARY.md](STAGE136_PHASE_SUMMARY.md) — full Stage 13.6 synthesis and honest boundary (3B still running).
- [STAGE136_HANDOFF.md](STAGE136_HANDOFF.md) — remaining Phase 3B gate commands and job IDs.
- [STAGE131_DOSE_MATCHED_RESULTS.md](STAGE131_DOSE_MATCHED_RESULTS.md) - Matched interventions, candidate count and timing, 23,040 dev episodes. [Chinese brief](STAGE131_DOSE_MATCHED_ZH.md) | [Reproduction](STAGE131_DOSE_MATCHED_REPRO.md)
- [docs/results/stage130_p0_shards/p0_survival_frontback.png](docs/results/stage130_p0_shards/p0_survival_frontback.png) — Figure 1.

## Current headline

- **P0-1:** Hopper F−L heterogeneity is mainly survival length (length component +358.0, rate −39.3); Walker F−L has both shorter survival and lower per-step reward (length −138.7, rate −203.8). F−L sign models: Hopper 15/24, Walker 3/24.
- **P0-2:** Equal-exposure front-8 vs back-8 on new Hopper models: front +15.24 [−10.63, 42.44], back **+197.99 [110.74, 266.62]**, interaction −11.07 [−64.27, 38.70]; actual calls 16 per mixed arm. This removes the 1-vs-15 exposure attack.
- **P1 Gate 1: FAIL.** Converged (200k) IQL makes B the best arm on both tasks; Hopper F-wins 0/12, LF32−Shuffle 0; Walker F-wins 4/12, matching +45.69 [0.00, 96.35]. Done head and dense search do not restore heterogeneity.
- **P2B root cause:** 12k IQL with the same Stage 13 components restores heterogeneity and matching (Hopper 6/12 F-wins, matching +128.59 [45.09, 192.91]; Walker 3/12, +157.18 [0.00, 287.20]). Twin-Q at 200k still fails H1. The Stage 12.0 phenomenon is primarily an **under-training artifact**.

## Code map

| Path | Purpose |
|---|---|
| `scripts/stage130/p0_shard_diagnostics.py` | P0-1 B/L/F survival and return decomposition |
| `scripts/stage130/plot_p0.py` | P0 figure |
| `scripts/stage130/p0b_front_back.py` | P0-2 equal-exposure crossover |
| `scripts/stage130/make_stage13_configs.py` | Stage 13 config generator |
| `scripts/stage130/train_stage13.py` | IQL/FQE/WM/DDPM role runner |
| `scripts/stage130/train_fqe_twin.py` | Twin-Q FQE (GPU) |
| `scripts/stage130/gate1_eval.py` | B/L/F evaluation under standard/dense5/dense1 |
| `scripts/stage130/gate1_summarize.py` | Gate 1 tables and done/dense comparisons |
| `scripts/stage130/prepare_minari_dataset.py` | Generic Minari MuJoCo exporter |

Frozen Stage 12.0 results (`docs/results/stage120_*`, paper draft) are unchanged;
Stage 13.0 writes to `runs/stage130_*` and `checkpoints/stage130` on hep0.
