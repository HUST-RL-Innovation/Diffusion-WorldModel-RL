# Stage 13.6 — phase summary, honest boundary, and handoff

**2027-01-01 update.** The [3B closure](STAGE136_ANTMAZE_HOLDOUT_RESULTS.md)
and [Phase 2 audit](STAGE137_MECHANISM_AUDIT.md) supersede the corresponding
claims and task status in the original snapshot below.

2026-12-31 22:25 CST · branch `stage13.6-ccfa` · Stage 13.6 is **not yet
fully complete**: Phases 1A, 1B, 3A and 2 are finished and reported; Phase 3B
protocols and code are locked and the 16 new-seed IQL jobs are running/pending
(4 running at 22:21, no 3B search result exists yet).  No Phase 3B claim is
made.

## 1. What is done

### Phase 1A — calibrated CQL × structural controls (dev 84–89, zero retrain)

- `CQL margin 0.01 + F_H0` remains catastrophic on Hopper/Walker
  (−1657.7 / −4728.3).  CQL+G4, CQL+L_H0 and CQL+A_H0_lcb2 also fail.
- `CQL + F_H0_s5` (cooling) and `CQL + L_H0_lcb2` (local + symmetric LCB) are
  safe on dev (Hopper +203.4 / +237.1; Walker −14.1 / −44.1; worst seeds
  −188 / −140 and −186 / −160) and positive on HC (+346.9 / +529.5).
  `TR16` (+163.4 / +26.7 / +151.1) and `RATSB2` (+184.1 / +26.5 / +112.7)
  are also safe dev arms.
- CQL's gain over plain structure is concentrated in Hopper safety
  (plain `F_H0_s5` −1819.2 → CQL +203.4; plain `L_H0_lcb2` −674.1 → +237.1);
  on HC, plain structure already gives most of the gain.  This is
  complementarity, not a universal SOTA gain.
- Pre-registered selection chose `CQL + L_H0_lcb2` and `CQL + F_H0_s5`.
  See `STAGE136_PHASE1_RESULTS.md`; commit `08c3ea4` locks Phase 2.

### Phase 1B — IDQL/SfBC full-episode dense1 (Holdout 96–107)

- Hopper: all IDQL/SfBC arms collapse by −2138 to −2520, 0/12 winning seeds.
- Walker: all arms collapse by −5332 to −5686, 0/12.
- HalfCheetah: only `SfBC β=5.0` is strongly positive (+749.7 [681.0,805.7],
  12/12); `β=2.0` neutral; `β=0.5` and IDQL expectiles strongly negative;
  greedy N32 −280.5.
- Therefore no single temperature/expectile is both safe on termination tasks
  and positive on HC.  See `STAGE136_PHASE1_RESULTS.md`.

### Phase 2 — MuJoCo 12-seed Holdout 96–107 (locked protocol `08c3ea4`)

- FQE calibration: **36/36 pass** (24 new +12 Hopper).
- Short-window F16_mean CQL−plain: Hopper **+734.5 [385.7,1147.9]**, 12/12;
  Walker **+857.4 [426.1,1324.9]**, 11/12; HC −0.6 ns.  CQL vs B: Hopper
  +15.0 ns; Walker **−299.6 [−576.6,−107.3]** (still below B); HC +11.5 ns.
- Dense1 CQL+F_H0 still fails: Hopper −1411.7, Walker −4923.7, HC +1149.7.
- Dense1 CQL+L_H0_lcb2 vs B: Hopper **+530.2 [219.7,875.8]** (worst −81.4);
  Walker **−143.4 [−247.3,−51.3]** (worst −400.5) → **fails the
  pre-registered mean >−100 safety criterion**; HC **+545.1 [522.7,568.6]**.
- Dense1 CQL+F_H0_s5 vs B: Hopper **+494.6 [207.0,815.0]** (worst −95.4);
  Walker **+5.5 [−46.3,58.7]** (worst −72.4); HC **+373.3 [337.6,403.0]**.
  **This is the single selected arm passing safety on both termination tasks
  and HC-positive on Holdout.**
- `arm − CQL F_H0`: L_H0_lcb2 +1941.9 / +4780.3 / −604.6 (Hopper/Walker/HC);
  F_H0_s5 +1906.3 / +4929.2 / −776.4.  Structured cooling rescues termination
  tasks but gives up part of the HC dense1 gain.
- Locked 18-test Holm family: **16/18 significant**, including the negative
  Walker L_H0_lcb2 vs B and the negative HC arm−CQL_F_H0 contrasts.  Full
  results and limitations: `STAGE136_PHASE2_RESULTS.md`.
- **MuJoCo is now frozen.**

### Phase 3A — AntMaze s134 pilot (Gates 1–3 PASS)

- FQE: 100k plain failed umaze TD (5.579 >5.0); validation-selected 15k fix
  passed, CQL α=.005 passed both tasks (q ratio 0.979/1.001, TD 4.56/1.11,
  gap 4.29/9.36).  α=.010 also passed; α=.005 selected as smallest passing;
  100k failure preserved; see `STAGE136_ANTMAZE_PILOT_ERRATA.md`.
- DDPM sanity: current checkpoint B umaze 58/64 = 90.6% [81.0,95.6], R16
  51/64 = 79.7% [68.3,87.7] → PASS.  Stage 13.5's saved 85.9% is not
  reproducible from the current rewritten checkpoint; both pass; see erratum.
- Short-window: F16 changes success by −6.2 pp (umaze) and +6.2 pp (medium);
  no collapse.  Mid-start short effects ≈0.
- Dense1: F_H0, CQL_F_H0 and IDQL_exp90 all 0% success on both tasks (64/64
  resets); L_H0 53.1% umaze /3.1% medium.  Failure is **stalling**:
  stall_all 90.6–100%, flip fraction is not elevated (medium B 0.161 vs
  F_H0 0.006).  Full evidence: `STAGE136_ANTMAZE_PILOT_RESULTS.md`.
- Gate 3 completeness PASS; graph:
  `docs/results/stage136_antmaze/antmaze_pilot_success_physical.png`.

## 2. What remains (Phase 3B, launched but incomplete)

- Protocol locked before any 3B seed: `STAGE136_ANTMAZE_PROTOCOL.md` (seeds
  s135–s142, n=8, both tasks; 18-test Holm family; 15k FQE + α=.005;
  base-policy and calibration gates) and implementation addendum
  `STAGE136_ANTMAZE_PROTOCOL_ADDENDUM.md`.
- Job `8766` (16 IQL jobs, s135–s142, array `%4`) is running: at 22:21 four
  jobs were at 100k–163k/1M steps, 12 pending.  Expected completion around
  06:00–07:00 CST on 2026-01-01, given the shared L40 queue and 2.3 h/job.
  Job `8867` (16 base-eval jobs) is queued with `afterok:8766`.
- Job `9079` is the CPU-only gatekeeper on `hepnode0`: it runs the remaining
  locked sequence automatically (base admission → DDPM/FQE → 32-model
  calibration → B/R16 DDPM gate → full probes → 18-test Holm) and stops on
  the first failed gate.  Status is in
  `runs/stage136_antmaze/3b_pipeline_status.json`.
- **No 3B DDPM/FQE/probe has been launched**, because the protocol requires
  base-policy admission first.  Scripts are ready:
  `stage136_antmaze_ddpm_seeds.sbatch`, `stage136_antmaze_fqe_seeds.sbatch`,
  `stage136_antmaze_holdout_probes.sbatch`, `stage136_antmaze_seed_fqe_calib.py`,
  `stage136_antmaze_r16_gate.py`, `stage136_antmaze_holdout_summary.py`.
- Exact next commands and gate checks are in `STAGE136_HANDOFF.md`.

## 3. Resource deviation and jobs

- `hepnode0` has no GPUs; all GPU work uses `hepnode1/3` (2×L40 each), never
  drained `hepnode2`.  A second wave of `bjh` jobs occupied 4 GPUs around
  21:48–22:08; our 3B IQL started at ~22:00 once 2 GPUs freed, and all four
  ran by 22:08.  This is why GPU phases are later than the roadmap's
  hepnode0-4×L40 assumption.
- Current jobs at 22:21: `8766` 4 R / 12 PD IQL; `8867` PD dependency.
- CPU Holdout and AntMaze probe jobs are complete; no CPU job remains except
  the dependent base eval.

## 4. Explicit limitations / non-claims

- Phase 2: only one of two dev-selected structural arms (`F_H0_s5`) passes
  Holdout safety on both termination tasks; `L_H0_lcb2` fails Walker
  (mean −143.4); do not describe the selected pair as universally safe.
  CQL+F_H0 still collapses; CQL is not a dense1 solution by itself.
  CQL short-window beats plain but does not reach B on Walker.
- Phase 1A/1B are dev/descriptive (no Holm family in Phase 1); Phase 2 is the
  confirmatory Holdout with Holm.
- AntMaze s134 is a single-seed pilot; 3B is not finished.  The old Stage 13.5
  B numbers and the current checkpoint's B numbers are not interchangeable.
- No paper-ready claim should say AntMaze 3B or multi-seed CQL Holdout is
  complete until the pending IQL/DDPM/FQE/probe jobs finish and the locked
  gates are checked.

## 5. Artifacts (new in Stage 13.6)

```text
STAGE136_PROTOCOL.md
STAGE136_PHASE1_RESULTS.md
STAGE136_MUJOCO_CQL_HOLDOUT_PROTOCOL.md / FAMILY.json
STAGE136_PHASE2_RESULTS.md
STAGE136_ANTMAZE_PILOT_RESULTS.md
STAGE136_ANTMAZE_PILOT_ERRATA.md
STAGE136_ANTMAZE_PROTOCOL.md / ADDENDUM.md / FAMILY.json
STAGE136_PHASE_SUMMARY.md / STAGE136_HANDOFF.md
docs/results/stage136_cql_complementarity/
docs/results/stage136_idql_dense1/
docs/results/stage136_cql_holdout_short/
docs/results/stage136_cql_holdout_dense1/
docs/results/stage136_cql_holdout/
docs/results/stage136_antmaze/
scripts/stage130/stage136_* and antmaze_causal_probes.py
checkpoints/stage136_cql/margin_a0.01/
checkpoints/stage136_antmaze/{plain,margin_a0.005,margin_a0.01,plain_100k,diff,iql}/
runs/stage136_* and runs/stage136_antmaze/
```
