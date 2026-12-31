# Stage 13.0 roadmap status

2026-12-17 · branch `stage13.0-gate1` · hep0 L40 (6 GPUs)

## Phase 0 — completed

| Task | Status | Evidence |
|---|---|---|
| P0-1 shard survival/termination diagnostics | **done** | `STAGE130_P0_RESULTS.md`, `docs/results/stage130_p0_shards/` |
| P0-2 equal-exposure front-8/back-8 (3,072 episodes) | **done** | `STAGE130_P0_RESULTS.md`, `docs/results/stage130_p0b_frontback/` |
| P0-3 GPU training pipeline + Minari exporter | **done** | L40 smoke for IQL/Twin-FQE/WM-done/WM-nodone/DDPM; `scripts/stage130/`; `prepare_minari_dataset.py`; eval remains CPU `run_arm` for now |

P0-2 key result: weighted front +15.24 [−10.63, 42.44], back **+197.99 [110.74, 266.62]**, interaction −11.07 [−64.27, 38.70]; planned and actual calls 16 per mixed arm (8 front / 8 back). This removes the 1-vs-15 exposure confound from X01/X02-A.

Note: P0-1's F−L numbers are descriptive model-average F−L contrasts, not the
Stage 12.0 matching contrast (LF32−Shuffle). They answer a different question.

## Phase 1 — in progress (Gate 1)

### P1-1 converged training

12 new seeds per task, **84–95**; seeds not used in Stage 11.8–12.0. All raw/code output is outside the Git branch under
`~/workspace/Diffusion-WorldModel-RL/runs/stage130/` and `checkpoints/stage130/` on hep0.

| Role | Steps | Config | Array | Device |
|---|---:|---|---|---|
| IQL actor | 200,000 | `configs/iql_*_s{84..95}.yaml` | `15299` (running) | GPU |
| Twin-Q FQE | 100,000 | `fqe_*` (2 independent critics) | `15452` | CPU (24 concurrent, waits for actors) |
| WM with done head | 30,000 | `world_done_*` | `15449` | CPU |
| WM no-done ablation | 30,000 | `world_nodone_*` | `15450` | CPU |
| DDPM proposal | 50,000 | `diff_*` | `15451` | CPU |

Mapping for array index 0–23: `task = walker if idx < 12 else hopper`; `seed = 84 + idx % 12`.
Every job requests `--gres=gpu:L40:1`, 4 CPUs, 32 GB; logs in `runs/stage130/logs/`.

CPU FQE/WM/DDPM were started after benchmarking single-thread CPU throughput
(FQE 2k steps 20s; WM 1k steps 21s; DDPM 1k steps 55s) and cancelling the
GPU-queued versions. This overlaps them with GPU IQL and avoids waiting for the
GPU queue serially; smoke tests verified the same code paths on GPU.

Evaluation arrays (queued with dependencies on the CPU roles):

| Evaluation | Array |
|---|---|
| standard test, done WM | `15585` |
| standard calibration, done WM | `15586` |
| standard test, no-done WM | `15587` |
| dense5 test, done WM | `15588` |
| dense1 test, 6 seeds (pilot) | submit after dense5 |

### P1-2 termination-head ablation

WM done vs no-done are trained for the same 12 seeds ×2 tasks at 30k steps. Evaluation will compare B/L/F and model-level F−L heterogeneity under the done and no-done WMs. P0-1 predicts this matters most for Hopper; a null result would weaken the termination-hazard explanation.

### P1-3 dense search protocol

Pending. `scripts/stage120/roles.py` currently fixes `STRIDE=5`, `INTERVENTIONS=16`. The Stage 13 evaluation will compare:
- original: stride 5, 16 interventions;
- dense5: stride 5, no 16 cap (up to 200);
- dense1: every step.

All 64 shared starts and the same B/L/F arms; report actual calls, early termination, and LF32−Shuffle.

## Gate 1

**Gate 1 FAIL (pre-registered rubric).** See [STAGE130_P1_RESULTS.md](STAGE130_P1_RESULTS.md).

- H1 fails: Hopper 0/12 F-wins; Walker 4/12.
- H2 fails: Hopper LF32−Shuffle 0.00; Walker +45.69 [0.00, 96.35].
- H3/H4: done head improves F but does not restore heterogeneity; dense5/dense1 make F worse.
- Converged IQL (200k) makes B the best arm on both tasks; Stage 12.0 F-benefit heterogeneity is not replicated.

**Next branch: Phase 2B/3B (diagnostic/repair).**

Phase 2B root cause is complete ([STAGE130_P2B_RESULTS.md](STAGE130_P2B_RESULTS.md)):

- **12k IQL** with the same Twin-Q/done WM/DDPM restores heterogeneity and matching:
  Hopper 6/12 F-wins, LF32−Shuffle +128.59 [45.09, 192.91]; Walker 3/12, +157.18
  [0.00, 287.20].
- **Single-Q FQE at 200k** still fails H1: Hopper 1/12, Walker 2/12; Twin-Q is not the
  primary cause.
- Done head and dense search are secondary magnitude effects, not the root cause.
- The Stage 12.0 phenomenon is primarily an **under-training artifact**; the next move
  is an intermediate-step dose curve and a diagnostic/repair paper line, not a
  converged model-dependent-range claim.

Stage 12.0 frozen C1/C2 numbers are unchanged and are not recomputed from Stage 13 training.

## Phase 2B-2 → Phase 3B-1 progress (2026-12-18)

- **2B-2a mechanism**: complete. Anchor-in-pool 0%, override 100%; H0 direct Q improves
  F dramatically vs H2 WM (Hopper 2588 vs 1774; Walker 6019 vs 5917); IQL-Q does not
  rescue F; FQE H0 still below B on Hopper. See `STAGE130_P2B2_RESULTS.md`.
- **2B-2c back−front**: complete. Weighted 4-batch +182.75 [95.34, 256.73]. See
  `STAGE130_P0_RESULTS.md`.
- **2B-2b dose**: 12k and 200k complete; 25k IQL complete; 50k IQL complete; 100k IQL
  in progress (4/12), FQE/eval pending. Not yet summarized.
- **3B-1 repair**: default gate safe at 200k standard/dense5 and preserves 12k gains,
  but Hopper dense1 still −102.1. Adding `max 2 overrides/episode` removes the dense1
  collapse: G0_L +cap2 gives −16.1 Hopper / +4.7 Walker at dense1, +25.9/+1.6 at
  standard, +33.4/+1.5 at dense5, +15.7/+61.2 at 12k standard. **Provisional Gate 2
  candidate: G0_L + cap2**, pending bootstrap CIs, holdout 96–107, and breadth
  (HalfCheetah/medium-replay/TD3+BC). See `STAGE130_P3B1_RESULTS.md`.
- Node note: hepnode1/2 are in `drain` with `Prolog error` (cannot be resumed by user
  hlx); only hepnode3 (2×L40, 32 effective CPU cores) is usable, so dose/repair
  evaluation runs are slower than planned.

### 2026-12-26 update

- Nodes recovered (hepnode0–3 all usable). 100k IQL+FQE and 100k standard/calibration
  evaluations completed; 25k/50k calibration/eval gaps filled.
- **Dose–response complete**: see `STAGE130_DOSE_RESULTS.md`. Hopper F-benefit is
  already gone by 25k (F-wins 0/6, F−L −1316); Walker F−L improves gradually
  (−550 → −575 → −458 → −175 → −132). The transition is between 12k and 25k.
- **Holdout 96–107 launched**: 24 models (12 seeds ×2 tasks), fresh IQL 200k, Twin-Q
  FQE 100k, done WM 30k, DDPM 50k. Training in progress; then G0_L + cap2 will be
  evaluated on standard/dense5/dense1 with `--seed-base 96 --half 12`.
- Gate 2 still provisional pending holdout.

### Gate 2 holdout result (2026-12-26)

- holdout 96–107 completed: 24 models, fresh IQL 200k / Twin-Q FQE 100k / done WM 30k / DDPM 50k.
- standard/dense5/dense1 evaluated for G0_L+cap2 and secondary variants; bootstrap over 12 models × 64 starts.
- **GATE 2 PASS (safety)**, not STRONG PASS: G0_L+cap2 Δ vs B = standard −0.7/+7.8,
  dense5 +0.1/+12.8, dense1 +22.5/−2.4 (Hopper/Walker); all pre-registered
  non-inferiority and no-collapse criteria pass; no standard/dense5 CI lower bound > 0.
- Next: Phase 3B-2 breadth (HalfCheetah-v5, medium-replay, TD3+BC) before any
  superiority claim. See `STAGE130_GATE2_RESULTS.md`.

### RATS Stage 1 (2026-12-26, dev 84–89)

- 24 five-member FQE ensembles trained (12k/200k ×2 tasks ×6 seeds, 100k steps).
- RATS mixed pool β=0.5: 12k Hopper +121.1, Walker +70.7; 200k standard
  +68.0/+1.1; but **200k dense1 Hopper −408.4** (β=2 still −102.8). No single β
  passes safety + gains.
- TR-only pool solves dense1: β=0.5 200k standard +72.2/+1.9, dense5 +55.5/+17.3,
  dense1 +9.9/+40.7 (Walker CI lower >0); but 12k gains only +11.5/+32.9.
- DDPM-only reproduces dense1 Hopper −426.0 and 12k gains +119.8/+77.4; DDPM is
  the dense1 collapse source and the weak-policy gain source; fixed mix inherits the
  collapse.
- Z separation: Walker z>1.5 4.8% (12k) vs 0.65% (200k); Hopper 0.17% vs 0.44% —
  Hopper separation fails; ensemble std does not differ (Walker 1.16 vs 1.09,
  Hopper 0.42 vs 0.45).
- **Stage 1 not passed**; no Phase 3B-2 breadth or holdout. Next: independent-bootstrap
  / RPF ensemble diversity, adaptive/AWR proposal authority. See
  `STAGE130_RATS_STAGE1_RESULTS.md`.
- Zero-retrain projected-DDPM control (`proj`, radius 0.30) also tested: 200k dense1
  Hopper −46.2 (no catastrophe) but 12k Hopper +12.3 / Walker −64.0; projection does
  not recover weak-policy gains. AWR-DDPM / independent-bootstrap ensemble remain
  the next options; data prep (medium-replay/HalfCheetah) failed on HuggingFace
  download timeout and was not retried.

### RATSB2 candidate (same day)

- Bounding only **global DDPM overrides** to 2/episode (local TR unbounded; not total
  cap2) rescues Stage 1: **RATSB2 β=0.6** gives 12k Hopper +106.6 [2.8,212.5],
  Walker +21.7; 200k standard +74.4/−1.1, dense5 −13.3/+21.6, dense1 +2.1/+25.5.
- β=0.5 gives more 12k gain (+121.2/+61.7) but dense1 Hopper −36.1; β=0.7 is safer
  at dense1 (+14.3/+28.3) but 12k Walker −26.8. Candidate: **RATSB2 β=0.6**.
- Caveat: Hopper Z-score separation remains unresolved (independent-bootstrap ensemble
  not trained); global proposal budget is a new component beyond the original RATS
  protocol. Freeze candidate for Phase 3B-2 / Gate 3 only with this caveat.
- Minari mirror retry failed: remote server has no version for
  `mujoco/hopper/medium-replay`; dataset ID/version must be resolved before breadth.

### Gate 3 holdout (2026-12-26, seeds 96–107)

- Fresh 24 ×5-member FQE ensembles trained on holdout actors; RATSB2 β=0.6 evaluated.
- Holdout Δ vs B: standard +78.5 Hopper/+6.8 Walker; dense5 +3.9/+13.7;
  dense1 +94.5/+0.7; all pre-registered safety/no-collapse criteria pass.
- No standard/dense5 CI lower bound >0: **GATE 3 SAFETY-ONLY**, not PASS.
- vs Gate 2 G0_L+cap2: RATSB2 improves Hopper standard (+78.5 vs −0.7) and dense1
  (+94.5 vs +22.5); Walker comparable.
- Phase 3B-2 breadth is blocked on missing Minari medium-replay/HalfCheetah data;
  TD3+BC breadth not started. See `STAGE130_GATE3_RESULTS.md`.

### Phase 3B-2 data unlock and medium-replay training (22:30)

- Minari has no medium-replay MuJoCo datasets; switched to official D4RL v2 HDF5
  from `rail.eecs.berkeley.edu`, downloaded with 24 parallel range chunks
  (`download_d4rl.py`):
  - hopper_medium_replay-v2.hdf5 (73 MB) → `data/stage130/hopper_medium_replay`
    (402k transitions, 402 episodes);
  - walker2d_medium_replay-v2.hdf5 (83 MB) → `data/stage130/walker_medium_replay`
    (TBD manifest; 10% val);
  - halfcheetah_medium-v2.hdf5 (227 MB) → `data/stage130/halfcheetah_medium`
    (900k train +100k val transitions).
- Medium-replay configs generated (`make_stage13_mr_configs.py`): IQL 200k,
  world_done 30k, DDPM 50k for seeds 84–89 ×2 tasks.
- World_done 12/12 and DDPM 12/12 complete; IQL 2/12 running; FQE ensembles waiting.
  **hepnode1/2 are in drain (`Prolog error`) again**, so only 2 L40s are available;
  12 IQL jobs need ~6 waves (~2.4 h). No medium-replay evaluation result yet.
- HalfCheetah task/config/eval support is not implemented yet; data is ready.

### Medium-replay results (00:20, dev 84–89)

- RATSB2 β=0.6, 6 models/task: all six protocol/task contrasts positive in point estimate:
  standard Hopper +40.8/Walker +174.4; dense5 +54.4/+182.2; dense1 +11.2/+239.2.
  All 95% CIs cross zero (6 seeds); dense1 does not collapse.
- Hopper medium-replay Z mean 1.11, z>1.5 22.3% (vs medium 0.27 / 0.44%);
  override rate 39.4% (Walker 24.8%). Strongest support so far for headroom/SNR.
- **Safety + positive trend, not significant positive claim**; 12-seed run needed.
  See `STAGE130_STAGE2_MR_RESULTS.md`.
- HalfCheetah IQL (6 seeds) is training; TD3+BC remains open.

### HalfCheetah results (01:07, dev 84–89)

- Seeds 84–89: fresh IQL 200k / done WM 30k / DDPM 50k / 5-member FQE 100k;
  B = 5057.9.
- RATSB2 β=0.6: standard −11.9 [−39.8, 17.1]; dense5 +17.2 [−17.4, 50.9];
  **dense1 +125.0 [99.4, 150.9], 6/6 seeds positive**.
- No early termination → dense1 does not collapse; instead search helps. Supports
  termination amplification as a major cause of the Hopper/Walker dense1 collapse.
- 6-seed dev only; TD3+BC and holdout breadth remain open. See
  `STAGE130_STAGE2_HC_RESULTS.md`.

### TD3+BC results (2026-12-27 20:00, dev 84–89)

- TD3+BC actors 200k (12 models, CPU) + 5-member FQE ensembles; RATSB2 β=0.6.
  B = 3191.2 Hopper / 6047.0 Walker.
- standard +52.9/+33.9 (5/6 wins each); dense5 +83.3/+11.5; dense1 +102.1/−0.5.
  All six contrasts positive in point estimate; dense1 does not collapse;
  6-seed CIs still cross zero.
- RATSB2 transfers to a second offline algorithm (safety + positive trend).
  12k TD3+BC convergence reversal and TD3 holdout remain open.
- Job scheduling honored the 4-tasks-per-node limit: TD3/FQE/eval arrays were
  explicitly split with `--nodelist` and `%4` per node.
- See `STAGE130_STAGE2_TD3_RESULTS.md`.

### Stage 13.1 necessity controls E1–E6 (2026-12-27 22:05)

- E1–E3 HalfCheetah dense1: RATSB2 +125.0; **TR16 +163.6 [136.2,191.9]**,
  **TR32 +186.0 [158.1,214.2]**, **Unlimited +267.8 [234.6,299.3]**; paired vs
  RATSB2: +38.7/+61.0/+142.9, all CI > 0. HC +125 is local-TR, not DDPM; the DDPM
  budget costs HC dense1 performance.
- E4 Hopper: 12k standard +106.6; 12k dense1 **+307.6 [91.2,570.5]**;
  200k standard +74.4; 200k dense1 +2.1; strong training-step × density interaction.
- E5 Hopper 200k dense1: anchor fallback +2.1 vs local-TR fallback −90.6; budget
  benefit relies on conservative anchor fallback.
- E6 Walker dense1: TR16 +48.3 [0.4,144.4] (6/6) > RATSB2 +25.5; TR32 +29.9;
  Unlimited +37.8; local TR is the cleanest safe search; no DDPM necessity.
- **Narrative correction**: do not claim DDPM necessity or RATSB2 superiority on
  dense1; DDPM budget is a Hopper/termination-safety device with anchor fallback.
  See `STAGE131_E1_E6_RESULTS.md`.

### Stage 13.1 MR split/IQL 2×2 (Hopper seed84, 22:31)

- Fixed split: `terminals|timeouts`, 2041 episodes (1837/204 train/val), shuffled
  seed130; train mean 462.3 / val 512.3 (old 441 / 870). B (64 starts):
  old β0.5 814.5; old β3 1186.5; fixed β0.5 699.7; fixed β3 1050.6.
- β=3 raises B by ~350–372; fixed split alone does not raise B; even fixed β3 is
  far below literature ~2500–3000. Other IQL implementation factors remain.
- Single-seed diagnostic only; MR claims remain unresolved/unsupported.
  See `STAGE131_MR_2X2_RESULTS.md`.

### HC dense1 unconstrained baselines (23:18)

- B 5057.9: F_H2 **−990.2 [−1731.6,−249.5]** (1/6); **F_H0 +937.5
  [838.7,1027.9] (6/6)**; **L_H2 +803.4 [744.5,841.2] (6/6)**.
- RATSB2 +125.0, TR16 +163.6, TR32 +186.0, Unlimited +267.8 — all far below
  F_H0/L_H2. HC dense1 is dominated by direct FQE or local+DDPM H2; RATSB2's
  filter/budget is over-conservative in no-termination regimes.
- H2 is catastrophic only in global-DDPM F (F_H2); local-nearest L_H2 is strong.
- Remaining: TD3/MR unconstrained baselines; G0_L+cap2 needs missing Twin-Q FQE.
  See `STAGE131_BASELINES_RESULTS.md`.

### TD3+BC dense1 unconstrained baselines (23:40)

- Hopper B 3191.2: F_H0 **−2937.9 [−3294.4,−2477.1]**; F_H2 **−2950.3**; RATSB2
  +102.1. Walker B 6047.0: F_H0 **−5774.9 [−5879.9,−5673.0]**; RATSB2 −0.5.
- Unconstrained search collapses on termination-risk tasks even for TD3+BC; RATSB2
  safety gate is meaningful there. Contrast HC dense1 (no termination): F_H0 +937.5,
  L_H2 +803.4, F_H2 −990.2.
- Remaining: MR unconstrained baselines, FQE independent-target/RPF, G0_L+cap2
  (needs missing Twin-Q FQE). See `STAGE131_TD3_BASELINES_RESULTS.md`.

### RPF + independent-target FQE diagnostic (2026-12-28 08:07)

- Hopper 12k/200k, 6 seeds, 100k FQE; ens_std rose to 2.31–3.0 (old ~0.42–0.45).
- RATSB2 standard: 12k −2.3 [−50.2,24.9]; 200k +0.7 [−3.0,5.3]; Z did not
  separate (zmean 0.094/0.130; z>1.5 0%/0.05%; old 0.44%/0.27%).
- 200k dense1: **−391.5 [−659.2,−153.7]**, 0/6 (old +2.1). RPF/independent target
  variant is over-dispersed / biased; not a safe uncertainty signal.
- **Negative diagnostic**: do not claim RPF fixes Z or safety; need separate
  ablations (independent target only, bootstrap, prior scale).
  See `STAGE131_RPF_RESULTS.md`.

### Reference-IQL extraction diagnostic (2026-12-28 08:32)

- Hopper seed84, beta3, 200k: project actor old split 1186.5 / fixed split 1050.6;
  **reference extraction (raw adv, clamp100, weighted MSE only)** old split
  **2031.6**, fixed split **1589.9**.
- Reference extraction improves B by +845.1 (+539.3 fixed); the project actor's
  standardized adv + clamp20 + extra BC was the largest single factor found.
- With reference extraction old split > fixed split (+441.7); split bug is real
  but not the dominant cause. Still below literature ~2500–3000; residual reward
  normalization/trainer details remain.
- Single seed; no significance claim; all MR RATSB2 claims remain provisional.
  See `STAGE131_MR_REF_IQL_RESULTS.md`.

### MR dense1 unconstrained baselines (2026-12-28 12:50)

- Hopper B 790.7: F_H0 +36.4 [−173.3,259.6]; F_H2 +28.4 [−97.7,145.3].
- Walker B 1697.6: **F_H0 +1046.1 [−66.2,2120.8]**; **F_H2 −769.7 [−1510.9,−96.1]**.
- Uses old weak MR IQL actors; provisional only. L_H2 not run; rerun after
  reference-IQL/FQE repair.
  See `STAGE131_MR_BASELINES_RESULTS.md`.

### Stage 13.2 Phase A1 holdout (96–107) — 2026-12-28 19:32

- Pre-registered in `STAGE132_HOLDOUT_PROTOCOL.md` (commit `7dff1c0`); 12 unseen
  seeds ×2 tasks; 8 arms; 5 endpoints ×2 tasks, Holm α=.05.
- **8/10 primary endpoints significant**: Hopper F16−F1 −770.3, A16−B −721.4,
  G4_true4−F16 +625.1; Walker F16−F1 −1135.8, A16−B −1175.4, G4_true4−F16 +803.2,
  L16−G4 +284.6, Burst−F16s5 −689.9. Hopper locality +145.6 raw p=.046 but Holm
  p=.093; Hopper spacing −86.3 ns.
- G4_true4 truly samples 4; measured only ~1.5× faster per call (3.97 vs 5.90 ms),
  not 8×; report honestly.
- Full report: `STAGE132_HOLDOUT_RESULTS_A1.md`.

### Stage 13.2 Phase A2 baseline cells (20:18)

- HC IQL L_H0 **+595.1 [555.2,630.8]** (6/6); still below F_H0 +937.5 / L_H2 +803.4.
- Termination tasks L_H0: Hopper IQL −1324.8; Walker IQL −287.0; Hopper TD3
  −1340.7; Walker TD3 −343.5. TD3 L_H2: Hopper −1936.5; Walker −219.1. TD3 Walker
  F_H2 −5917.9.
- Locality alone is insufficient on termination tasks; K/spacing/anchor-fallback
  remain necessary. See `STAGE132_A2_RESULTS.md`.

### Stage 13.2 Phase A3 no-termination counterfactual (20:25)

- Hopper no-termination: F16−F1 −333.2 raw p=.041 but Holm .204; A16−B −298.9 ns;
  G4−F16 +311.7 raw .060 ns; unhealthy steps B 112 → F16 200. Termination is a
  major amplifier.
- Walker no-termination: F16−F1 −687.4, A16−B −645.4, G4−F16 +504.2,
  Burst−F16s5 −488.8 all Holm-significant; unhealthy B 4.3 → F16 91. Physical
  instability persists independent of termination.
- Exploratory; see `STAGE132_A3_RESULTS.md`.

### Stage 13.2 Phase B2 Kostrikov-IQL gate (20:51)

- Fixed MR splits, seed84, 200k; q_loss 5.0/5.6 (old 28–64); reward norm scales
  .313/.239.
- B: Hopper **1476.4** (threshold ≥2500), Walker **2382.6** (threshold ≥3000).
  **KILL / FAIL** both; MR excluded from main confirmatory table.
- Hopper 1476 < fixed reference extraction 1589.9; full Kostrikov change did not
  improve Hopper. See `STAGE132_B2_RESULTS.md`.

### Stage 13.2 Phase B1 true-frozen RPF gate (21:53)

- Fixed priors (frozen/no optimizer/no EMA), per-member independent batches;
  groups: IndepTarget+IndepBatch; TrueFrozenRPF prior0.1.
- Indep: 12k std +35.4; 200k std −16.2; Z mean .086/.106; dense1 unlimited
  **−406.2**. RPF: 12k +29.5; 200k −1.1; Z .100/.118; dense1 **−70.2**.
- **KILL both** (no Z separation; dense1 below −30). Close RPF line; report as
  negative calibration diagnostic. Old STAGE131 RPF run was not a clean frozen-RPF
  test (priors unfrozen, prior1.0); this is the valid re-test.
  See `STAGE132_B1_RESULTS.md`.

### Stage 13.2 Phase C started (22:01)

- Gate 4B protocol frozen: 5 cells (Hopper/Walker IQL+TD3, HalfCheetah IQL),
  seeds 96–107; HR-Search = F_H0 if h_data==0 else TR16; offline h_data:
  Hopper 0.0006495, Walker 0.00005665, HC 0.
- 12k IQL Holdout actors (24) trained; 12k FQE ensembles (24) launched 22:03.
- TD3+BC and HalfCheetah Holdout training still pending; Phase C not complete.
  See `STAGE132_GATE4B_PROTOCOL.md`, `STAGE132_GATE4B_DATA.md`.

### Stage 13.2 Gate 4B partial — 12k IQL Holdout dense1 (23:10)

- 24 new 12k IQL actors + 24 FQE ensembles; TR16 HR branch on 96–107:
  Hopper B 889.4, TR16 +10.4 [−24.3,44.3] (7/12); Walker B 1949.3, TR16
  +194.7 [−76.5,508.3] (9/12). Both CIs cross zero; no collapse.
- Dev 12k dense1 RATSB2 +307.6 did not replicate for frozen TR16 HR on holdout.
- Phase C incomplete: TD3/HC Holdout training, Family A 5-cell causal and
  HR-Search 200k Family B still pending. See `STAGE132_GATE4B_12K_RESULTS.md`.

### Phase C training in progress (23:49)

- TD3+BC Holdout 200k actors: 10/24 saved; 6 running (2 GPUs/node), 8 pending;
  no FQE yet. `stage73` absolute-output logging path fixed (`3c6b094`).
- HalfCheetah Holdout configs generated for 12k/200k IQL, 30k WM, 50k DDPM
  (seeds96–107) plus `holdout_hc_{iql,other}.sbatch`; training not launched yet
  (GPUs still busy with TD3).
- Gate 4B remains incomplete; no new holdout claim.

### Gate 4B TD3+BC Holdout 200k HR-Search (08:06)

- 24 TD3 Holdout actors + 24 FQE; HR-Search = TR16 dense1:
  Hopper B 2830.1, **TR16 +172.6 [11.7,342.5] (9/12)**; Walker B 6026.5,
  TR16 +2.8 [−51.3,71.9] (5/12).
- Hopper positive significant; Walker safe/neutral; no collapse.
- Family A TD3 causal matrix and TD3 unconstrained Holdout baselines not run.
  HalfCheetah IQL Holdout 200k launched 08:07. See `STAGE132_GATE4B_TD3_RESULTS.md`.

### Gate 4B Family B 5-cell HR-Search completed (12:24)

- HC IQL 200k: **+1028.5 [972.5,1074.0], 12/12, Holm p=.00025 — significant**.
- Hopper TD3+BC: +172.6 [10.7,339.6], raw p=.035, **Holm p=.142 (ns)**.
- Hopper IQL: +142.5 [−24.4,325.7], Holm .217; Walker IQL +25.7 [−2.4,60.2],
  Holm .217; Walker TD3 +2.8 [−50.9,71.4], Holm .989.
- All five cells pass pre-registered safety (CI lower >−100; worst model >−500).
- Family B complete: safety pass, but only HC has a Holm-significant positive.
  Gate 4B still not complete: Family A 5-cell causal and TD3/HC unconstrained
  Holdout baselines pending. See `STAGE132_GATE4B_HR_RESULTS.md`.

### Gate 4B Family A 5-cell causal matrix completed (12:44)

- 120 shards, 5 cells ×12 seeds ×64 starts, 8 arms, 25 pre-registered endpoints;
  **16/25 Holm-significant**.
- HalfCheetah: all causal effects ≈0/ns. Hopper IQL/TD3: exposure, anchor,
  selection-pressure significant; locality/spacing ns. Walker IQL/TD3: all five
  incl. locality +285/+312 and spacing −690/−664 significant.
- G4_true4 latency ~3.9–4.0 ms/call vs ~5.9–6.0 ms (~1.5×, not 8×).
- Family A and Family B primary matrices now complete; remaining descriptive
  gaps: TD3/HC unconstrained dense1 Holdout baselines and TD3/HC 12k arms.
  See `STAGE132_GATE4B_FAMILY_A_RESULTS.md`.

### Stage 13.3 Step 1.1 scorer controls (19:36)

- Branch `stage13.3-pessimism`; 120 shards, 5 cells ×12 seeds ×64 starts, 8
  arms (7 TD3), 33-test Holm family.
- 21/33 primary contrasts Holm-significant. Hopper: lcb2/A16_lcb2 reduced to
  −236/−228 (raw CI below 0, Holm ns) vs F16_mean −720; minQ/soft/iqlQ still
  significantly negative. Walker: every scorer including minQ −658/−665,
  lcb2 −365/−455, A16_lcb2 −431/−533, soft −721/−691, iqlQ −2490 is
  Holm-significant below B. HC FQE-based scorers ≈0/ns; IQL twin-Q −135 and
  R16 −99.5 significant negative. R16 Hopper ns, Walker −822/−804.
- **Collapse is not merely naive mean-Q argmax**: pessimistic/soft/IQL-Q do not
  eliminate Walker collapse; structural controls remain necessary.
  See `STAGE133_SCORER_RESULTS.md`.

### Stage 13.3 Step 1.3 failure dynamics (19:38)

- Hopper F16: survival 0.86 at k=15, p90 angle 0.18 vs B 0.15; G4 0.98, L16 1.0.
  Walker survival still ~1.0 at k=25 for all arms (failure delayed); p90 angle
  F16 0.87 vs B 0.67 at k=25.
- A3 unhealthy occurs later than k=25; full-episode mean unhealthy Walker
  B 4.3 → F16 91; ever-unhealthy .021→.151. Hopper 112→200.
- First-decision predicted positive gain 99.5–100% in termination cells while
  mean observed discounted F1−B is −0.085/−0.125/−2.19/−3.61; HC +0.076.
  Sign-error fraction among pred-positive is 51–63% (not >95%); report honestly.
- Cleaner boundary: irreversible loss-of-stability basin, with termination as
  secondary amplifier; HR-Search is invalidated by A3 Walker and remains only a
  diagnostic heuristic. See `STAGE133_DYNAMICS_RESULTS.md`.

### Stage 13.3 Step 1.2 baselines in progress (20:00)

- Holdout dense1 baseline driver running: Hopper IQL F_H0/L_H0/F_H2/L_H2 done,
  Walker IQL F_H0/L_H0/F_H2 done, Walker L_H2 running; TD3+BC cells and HC
  F_H2/L_H0/L_H2/TR16 pending; 12k RATSB2 standard/dense1 + F_H0 still pending.
- Branch `stage13.3-pessimism`; no Step 1.2 result read yet.

### Stage 13.3 Step 1.2 dense1 baselines completed (21:16)

- 5-cell Holdout 96–107 baselines filled: termination cells F_H0/F_H2/L_H0/L_H2
  all collapse massively (e.g. Hopper F_H0 −2544.7, F_H2 −2617.6, L_H0 −1141.4,
  L_H2 −1719.5; Walker F_H0 −5655.5, F_H2 −5813.6, L_H0 −466.9, L_H2 −480.2);
  TR16 remains safe (+142.5/+25.7 IQL, +172.6/+2.8 TD3).
- HC: F_H0 +1028.5, L_H2 +772.0, L_H0 +620.7, TR16 +181.6, F_H2 −704.4.
- 12k RATSB2/F_H0 Holdout checks launched 21:16. See `STAGE133_BASELINES_RESULTS.md`.

### Stage 13.3 Step 1.2 12k Holdout checks completed (21:27)

- Hopper 12k: **RATSB2 standard +149.2 [80.8,235.1] (12/12)**; dense1
  **+225.0 [126.7,338.3] (12/12)**; F_H0 −683.7; TR16 +10.4 ns.
- Walker 12k: RATSB2 standard +10.5 ns; dense1 +141.6 [−30.8,320.7] (9/12);
  F_H0 −1792.5; TR16 +194.7 ns.
- 12k dev RATSB2 partial replication for Hopper; HR-Search TR16 misses it;
  F_H0 collapses on 12k. See `STAGE133_12K_RESULTS.md`.

### Stage 13.4 Phase 2 (Route B) started — 2026-12-30 00:29

- Branch `stage13.4-phase2` created from `stage13.3-pessimism`.
- CQL penalty implemented (`--cql-alpha`, K=10); **Hopper dev 84–85 pilot**:
  plain F16_mean −476.2; CQL α=0.1 +108.7, α=1 +66.6, α=5 +152.0; all pass
  collapse-reduction criterion. **α=0.1 selected** (smallest passing, lowest Q
  inflation: q mean 761 vs plain ~360; α=1/5 q 4.4k/20.3k).
- Confirm seeds 86–89 α=0.1 FQE training running (4 GPUs, started 00:28).
- AntMaze v2 HDF5 downloaded and converted (umaze 10154 eps / medium-diverse
  2959 eps; 29 obs/8 act); `gymnasium_robotics` v4 env installed; IQL gate
  (1M, tau=.9, beta=10, Kostrikov-IQL) running on 2 GPUs since 00:19.
- No Holdout/CQL-vs-plain or AntMaze gate result yet.

### Stage 13.4 CQL α=0.1 6-seed dev confirmation (00:53)

- Hopper dev 84–89 B=3216.9: plain F16_mean −860.9; CQL α=0.1 **+59.4
  [−35.8,202.3]**, minQ −18.2, lcb2 +15.5, A16_lcb2 −3.1, soft +37.4; all CQL
  CIs cross zero (no significant positive claim) but Hopper collapse eliminated.
- CQL Holdout Hopper (96–107, 12 seeds, α=.1) launched 00:55; AntMaze IQL gate
  running (~330k/1M at 00:53). See `STAGE134_CQL_CONFIRM_RESULTS.md`.

### Stage 13.4 CQL Holdout result + AntMaze gate status (13:35)

- **CQL α=0.1 Hopper Holdout 96–107**: plain F16_mean −719.5 → CQL **+50.4
  [−52.0,157.6]**; CQL−plain F16_mean **+769.9 [431.7,1174.1] (12/12)**;
  minQ +19.4, lcb2 +52.4, A16_lcb2 **+103.8 [10.5,212.1]**, soft +34.2.
  IQL-Q remains −628.4; R16 unchanged +23.2. Exploratory (no pre-registered
  multiple-comparison family); strong Hopper CQL safety result.
- **AntMaze gate NOT PASSED/INVALID**: IQL trained 1M, but gymnasium_robotics v4
  obs/goal is incompatible with D4RL v2 (obs29 qpos+qvel, goal 1.8/9.74 vs v4
  obs27+goal -0.46/-4.92). Gate eval 0% is not evidence; need D4RL-native env.
  See `STAGE134_CQL_HOLDOUT_RESULTS.md`, `STAGE134_ANTMAZE_GATE_RESULTS.md`.
  (Superseded by the validated adapter result at 20:55 below: gate FAILS
  validly at umaze 62.5% and medium-diverse 0%.)

### Stage 13.4 CQL Walker/HC tradeoff (14:36)

- Walker dev 84–89: plain F16_mean −789.1 → CQL α=.1 −105.0 [−267.4,43.3];
  minQ −24.9, lcb2 −101.3, A16_lcb2 −66.3, soft −279.6; CQL mitigates but does
  not fully eliminate Walker collapse.
- HC dev 84–89 short window: plain F16_mean −15.5 ns → CQL −39.6 [−68.8,−10.2];
  minQ −44.6, A16_lcb2 −33.2, soft −79.2. CQL costs non-termination return.
- CQL is Hopper-strong / Walker-partial / HC-costly; not universal. Full HC
  dense1 CQL test remains. See `STAGE134_CQL_TRADEOFF_RESULTS.md`.

### Stage 13.4 CQL dense1 full-episode tradeoff (14:50)

- **HC dev dense1 F_H0**: plain +937.5 → CQL **−2307.7 [−2631.7,−1985.9]**, 0/6.
  CQL destroys the HalfCheetah dense1 positive scaling.
- **Hopper dev dense1 F_H0**: plain −2930.9 → CQL **−1599.6 [−1880.2,−1286.2]**,
  0/6; ~1331 improvement but still catastrophic. The short-window Hopper safety
  fix does not survive dense1.
- CQL α=0.1 is a strong short-window Hopper diagnostic but **not a universal safe
  search solution**; severe benefit cost on HC. See `STAGE134_CQL_DENSE1_RESULTS.md`.

### Stage 13.5 audit — two implementation bugs found and fixed (2026-12-31 02:00)

- **CQL bug:** Stage 13.4 CQL computed the penalty with raw `q_all` (10× the TD
  `scaled_q`) and omitted `q_data` from the logsumexp, causing 2×–70× Q inflation
  and TD RMSE 45–2208. All old `stage134_cql*` scalar claims are **retracted**.
  Fixed in `train_fqe_ensemble.py` with scaled-space `margin` and `cql_h` modes
  plus `val_q_rand_mean`/`ood_gap` diagnostics.
- **F16_iqlQ bug:** `load_actor` loaded only actor weights, leaving IQL q1/q2/v
  random; old Stage 13.3/13.4 F16_iqlQ rows are **retracted**. `load_actor` now
  loads q1/q2/v; corrected full-IQL greedy N32 is Hopper 2120.7, Walker 4791.7,
  HC 5034.4. See `STAGE135_ERRATA_AND_AUDIT.md`.

### Stage 13.5 Task 2 — correct IDQL/SfBC + full-horizon trace (02:00)

- 72 CPU shards, zero retraining, 3 IQL Holdout cells, 10 arms. IDQL expectile
  is safe/neutral on Hopper (exp70_N32 +29.3, exp90_N32 +10.6, exp70_N4 +52.6);
  Walker all arms below B, best exp90_N32 −370.6 vs greedy_N32 −1248.0 and R16
  −822.4; HC greedy N4/N32 neutral, expectile −61 to −111, SfBC β=5 +8.9 ns.
  SfBC low β safe / high β collapses on Hopper/Walker.
- Full-horizon trace: Hopper F16 survival 0.85 at k=50 vs B 1.00; Walker F16
  starts failing at k≈100–200 (0.90 at k=140, plateau ~0.81, 19.5% ever
  unhealthy); A3 health survival confirms delay; R16 Walker early failure
  (0.88 by k=50). See `STAGE135_IDQL_SFBC_RESULTS.md`,
  `STAGE135_TRACE_RESULTS.md`, `docs/results/stage135_trace/full_horizon_trace.png`.

### Stage 13.5 Task 1 — calibrated CQL frontier (04:20)

- 100k calibration: plain q=363.99; **margin α=.01** q=374.60 (1.029×), TD 0.781,
  gap 15.5; **cql_h α=.02** q=374.67 (1.029×), TD 0.878, gap 10.6 both PASS.
  margin .05/.2/1.0 and cql_h .1 fail the 1.05× gate.
- Dev short-window 6 seeds: Hopper F16_mean plain −860.9 → margin −122.9
  (CQL−plain +737.9, 6/6); Walker plain −789.1 → −75.3 (CQL−plain +713.8, 6/6);
  HC plain −15.5 → −37.8 (CQL−plain −22.4, ns). cql_h 0.02 all 3 tasks:
  Hopper F16_mean −210.8 (CQL−plain +650.1, 6/6); Walker −125.8 (+663.3, 5/6);
  HC −5.9 (+9.5, neutral).
- Dev dense1 F_H0: Hopper plain 286.0 → margin 1559.2 (Δ−1657.7, still collapse);
  Walker plain 273.8 → 1316.3 (Δ−4728.3, still collapse); **HC plain 5995.4
  (+937.5) → margin 6189.7 (+1131.8), CQL−plain +194.3 (6/6) preserved**.
  cql_h dense1: Hopper 1422.7 (Δ−1794.2), Walker 642.8 (Δ−5401.8), both still
  collapse; HC 6170.9 (Δ+1113.1), CQL−plain +175.6 (6/6), also preserved.
- Holdout Hopper 96–107: short-window plain F16_mean −719.5 → margin +15.0
  (CQL−plain **+734.5 [387.1,1148.6], 12/12**), CQL-vs-B CI crosses zero;
  dense1 plain 292.8 → 1425.8 (Δ−1411.7), still collapse.
- Interpretation: calibrated CQL is a **short-window safety critic that preserves
  HC dense1**, not a dense1 solution; the old HC-destroying tradeoff was the bug.
  See `STAGE135_CQL_CALIBRATION_RESULTS.md`, `STAGE135_CQL_FIX_RESULTS.md`.

### Stage 13.5 Task 3 — AntMaze 1-shot gate **PASS** (02:26)

- Fixed IQL (1M, seed 134): reward shift −1, Gaussian actor, true timeout
  trajectory split (umaze 1284/143, medium 900/100), validated D4RL-compatible
  environment, 64 starts.
- **umaze 55/64 = 85.9%** (threshold ≥75%) and **medium-diverse 46/64 = 71.9%**
  (threshold ≥55%) both PASS. Previous seed-134 62.5%/0% superseded.
- CCF-A branch opened: next is 6–12 seeds IQL+DDPM+FQE and F1/F16/A16/G4/L16/
  Burst probes to test the predicted physical instability basin. Not yet run.
  See `STAGE135_ANTMAZE_1SHOT_RESULTS.md`.

### Stage 13.5 final summary (04:30)

- Phase closed with: calibrated CQL short-window safety + HC dense1 preservation
  but dense1 Hopper/Walker failure; correct IDQL/SfBC baselines; full-horizon
  trace; AntMaze 1-shot PASS. CCF-A expansion is the next 5–7 day campaign.
  See `STAGE135_PHASE_SUMMARY.md`.

### Stage 13.4 AntMaze adapter + valid gate (20:55)

- Initial AntMaze 0%/0% with gymnasium_robotics AntMaze-v4 was **invalid**:
  v4 obs27+goal differs from D4RL obs29=qpos+qvel, v4 maps randomize reset/goal,
  and v4 Ant dynamics (dt .05, torque ±150) differ from D4RL ant.xml (dt .1,
  torque ±30 for normalized actions).
- Built validated D4RL-compatible adapter (`antmaze_d4rl_env.py`): D4RL 1.1
  ant.xml dynamics, U_MAZE_TEST/BIG_MAZE_TEST maps with y-flip rows, 29-D
  qpos+qvel, R-cell reset, per-reset G-cell goal, success radius 0.5. First-step
  dataset action replay max abs error ~0.0025.
- **Valid IQL base-policy gate FAILS**: umaze 40/64 = **62.5%** (threshold 75%),
  medium-diverse 0/64 = **0%** (threshold 55%). Per protocol no 6–12 seed
  expansion, AntMaze search, HR-Search or F_H0 was run; AntMaze excluded from
  main table. TD3+BC not run. See `STAGE134_ANTMAZE_GATE_RESULTS.md`.
- Dataset counts corrected: umaze 1427 trajectories, 413 (28.9%) with ≥1
  success, 8727 success events; medium 1000 trajectories, 113 (11.3%), 1959
  events. Earlier 10154/2959 episode counts and 85.9%/66.2% success rates are
  withdrawn (protocol erratum).

### Stage 13.4 Phase 2 final status (20:55)

- CQL α=0.1: Hopper dev/Holdout short-window collapse eliminated (Holdout
  CQL−plain F16_mean +769.9, 12/12), but Walker only partially mitigated, HC
  short-window costly, HC dense1 F_H0 +937.5 → −2307.7, Hopper dense1 still
  −1599.6 (0/6). CQL is a Hopper short-window safety diagnostic, not a general
  safe-search method.
- AntMaze gate validly fails; no AntMaze search. Modern IDQL/SfBC, Holdout
  G4/L16, Walker CQL dense1, and AntMaze TD3+BC were not run and are not
  claimed.
- Phase 2 ends as a mixed/negative result with an exploratory Hopper CQL
  positive and a documented conservative-vs-return tradeoff. See
  `STAGE134_PHASE2_SUMMARY.md` and `STAGE134_PHASE2_PROTOCOL_ERRATA.md`.

### Stage 13.1 matched action interventions (2026-12-28)

- Slurm 4360-4362 and 4420-4422 on hep0, 23,040 episodes, development seeds 84-89 only.
- With mean ensemble FQE ranking all 32 diffusion proposals, 16 consecutive opportunities vs one cost 704-872 points on Hopper and Walker2d, for both IQL and TD3+BC. HalfCheetah IQL showed no clear loss over this short window.
- Restricting final selection to the first four proposals recovered 550-787 points in those four cells. Adding the original actor as another ranked candidate gave no clear protection.
- Matched-window bursts showed losses on Walker2d, with inconclusive effects on Hopper. These are exploratory controls. A gain over the base policy has not been established.
- [Report](STAGE131_DOSE_MATCHED_RESULTS.md) | [Chinese brief](STAGE131_DOSE_MATCHED_ZH.md) | [Reproduction](STAGE131_DOSE_MATCHED_REPRO.md)

### Stage 13.6 — CCF-A closure (2026-12-31, in progress)

- **Phase 1A (zero-retrain CQL × structural dense1, dev 84–89)**: CQL alone
  (`F_H0`) still collapses Hopper/Walker (−1657.7 / −4728.3); CQL + cooling
  (`F_H0_s5`) and CQL + local+LCB (`L_H0_lcb2`) are dev-safe and HC-positive.
  Pre-registered selection chose `L_H0_lcb2` and `F_H0_s5`.
  See `STAGE136_PHASE1_RESULTS.md`.
- **Phase 1B (IDQL/SfBC full dense1 Holdout 96–107)**: all arms collapse on
  Hopper/Walker (−2138 to −5686); only `SfBC β=5.0` is positive on HC
  (+749.7, 12/12).  No single temperature/expectile transfers across tasks.
- **Phase 2 (MuJoCo 12-seed Holdout)**: 36/36 FQE calibration pass.  Short
  F16 CQL−plain +734.5 (Hopper, 12/12) and +857.4 (Walker, 11/12), HC neutral;
  CQL vs B still −299.6 on Walker short.  Dense1 CQL+F_H0 still collapses on
  termination tasks.  **CQL+F_H0_s5 passes both termination safety and HC
  positive criteria** (Hopper +494.6, Walker +5.5, HC +373.3); CQL+L_H0_lcb2
  fails Walker safety (−143.4).  16/18 locked Holm tests significant,
  including the negative results.  See `STAGE136_PHASE2_RESULTS.md`.
  **MuJoCo frozen.**
- **Phase 3A (AntMaze s134 pilot)**: Gates 1–3 PASS (FQE 15k/α=.005
  calibration; B umaze 90.6%, R16 79.7%; 64-reset short/dense/mid probes).
  Dense1 F_H0/CQL_F_H0/IDQL_exp90 all 0% success; failure is stalling
  (stall 90–100%), not flipping.  See `STAGE136_ANTMAZE_PILOT_RESULTS.md`,
  `STAGE136_ANTMAZE_PILOT_ERRATA.md`.
- **Phase 3B (s135–s142, n=8)**: protocol locked; 16 IQL jobs running/pending
  (job `8766`), base eval dependent (`8867`).  DDPM/FQE/probes not launched
  pending base admission; commands in `STAGE136_HANDOFF.md`.
  See `STAGE136_PHASE_SUMMARY.md`.

## Next commands

```bash
# monitor
squeue -u "$USER" -o "%i %j %T %M %R"
ls ~/workspace/Diffusion-WorldModel-RL/checkpoints/stage130 | sort
# logs
tail -n 20 ~/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/iql_*.out
```
