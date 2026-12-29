# Stage 13.4 Phase 2 protocol (Route B; pre-registered before results)

2026-12-30 · branch `stage13.4-phase2` · user selected Route B after Stage 13.3
Phase 1. Scope: conservative CQL critic (Step 2.1) and D4RL AntMaze extrapolation
(Step 2.2). No Phase 2 result has been read when this is committed.

## Step 2.1 — CQL conservative FQE

- Add standard CQL penalty to the existing 5-member FQE (`--cql-alpha`,
  `--cql-k 10` uniform random actions in [-1,1], per-member logsumexp penalty
  added to TD loss; shared batch; no CQL at validation; prior behavior unchanged
  when alpha=0).
- **Budget-staged alpha pilot** (dev Hopper seeds 84–85; 100k FQE; actor 200k):
  alpha ∈ {0.1, 1.0, 5.0}. Evaluate short-window arms `B, F16_mean, F16_minQ,
  F16_lcb2, F16_soft` on dev 84–85 (64 starts each; same start/noise). PASS-to-
  expand criterion (pre-registered): selected alpha must reduce mean
  `F16_mean−B` collapse relative to plain FQE by >200 points without making
  `F16_lcb2/B` worse. If no alpha passes, report CQL negative and do not run
  full 6-seed or Holdout.
- If alpha passes: confirm selected alpha on dev seeds 84–89 for Hopper (and
  Walker if budget allows); then Holdout 96–107 CQL-vs-plain comparison
  (`F16_mean`, `F16_minQ`, `F16_lcb2`, `F16_soft`, G4/L16 if resources permit).
  CQL training is 100k FQE, 5 members, same data/seed, no other changes.
- Expected: CQL reduces F16 collapse but compresses HC F_H0 gains; report the
  conservative-vs-test-time-return tradeoff even if negative.

## Step 2.2 — AntMaze gate

- Data: D4RL v2 `antmaze-umaze-v2` and `antmaze-medium-diverse-v2` (TFDS
  `ant_maze_v2/..._fixed.hdf5`, downloaded). 1M transitions each; obs 29 =
  gymnasium_robotics AntMaze observation (27) + goal (2); action 8. Data split
  by episode (terminals|timeouts), 90/10; `terminals` kept for bootstrap.
- Env: `gymnasium_robotics` `AntMaze_UMaze-v4` and
  `AntMaze_Medium_Diverse_GR-v4` (recovered D4RL-compatible); success from
  `info["success"]`; sparse 0/1 reward.
- Base-policy gate **before any search experiment** (single seed, then expand
  only if pass): IQL (and/or TD3+BC) 1M-step-class training; evaluate 64 starts;
  PASS if umaze success ≥75% and medium-diverse ≥55%. If fail, do not force
  AntMaze into the paper (as with MR).
- If base gate passes: train 6–12 seeds and run the same short-window causal
  probes / HR-Search / F_H0 comparison; report only after gate pass.

## Decision discipline

- No hyperparameter change after seeing a gate result except the pre-registered
  alpha selection; CQL/HC/AntMaze failures are reported, not hidden.
- No claim that Phase 2 completes today; milestones are recorded in
  `STAGE130_ROADMAP_STATUS.md`.
- Max 4 tasks/node; CQL GPU runs use 2 GPUs/node; data-only work on CPU.
