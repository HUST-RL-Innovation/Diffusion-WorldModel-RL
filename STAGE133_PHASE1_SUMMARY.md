# Stage 13.3 Phase 1 — synthesis (post-hoc complete)

2026-12-29 · branch `stage13.3-pessimism` · pre-registered Step 1.1 protocol;
Step 1.2/1.3 are zero-retraining diagnostic analyses of Holdout 96–107.

## What Phase 1 established

1. **Collapse is not merely naive mean-Q argmax.**
   Step 1.1 (33 pre-registered tests, Holm): pessimistic/soft scores reduce Hopper
   collapse (lcb2/A16_lcb2 −236/−228 vs F16_mean −720; raw CIs below 0, Holm ns),
   but **Walker remains catastrophic for every scorer** (minQ −658/−665, lcb2
   −365/−455, A16_lcb2 −431/−533, soft −721/−691, IQL twin-Q −2490; all Holm
   significant below B). IQL twin-Q is worse than FQE on Hopper/Walker and harms
   HC (−135). Structural constraints (K/locality/spacing) remain necessary.
2. **Holdout dense1 baselines now align with Holdout seeds.**
   Step 1.2: on four termination cells, F_H0/F_H2/L_H0/L_H2 all collapse
   (Hopper F_H0/F_H2 ≈ −2550/−2620; Walker ≈ −5600/−5800; L_H0/L_H2 still negative);
   only TR16 preserves safety. HC is the mirror: F_H0 +1028.5, L_H2 +772.0,
   L_H0 +620.7, TR16 +181.6, F_H2 −704.4.
3. **12k positive effect needs global DDPM proposals.**
   Step 1.2: Hopper 12k RATSB2 standard +149.2 (12/12) and dense1 +225.0 (12/12)
   on Holdout; TR16 only +10.4 ns; F_H0 −683.7. Walker 12k RATSB2 dense1 +141.6
   (CI crosses 0). This partially revives a limited RATSB2 12k claim for Hopper,
   but invalidates the HR-Search (TR16) rule for undertrained policies.
4. **Failure dynamics and the boundary.**
   Step 1.3: Hopper F16 survival falls to 0.86 by k=15 while G4/L16 stay ≥0.98;
   Walker failure is delayed beyond the 25-step window (full-episode unhealthy
   steps B 4.3 → F16 91). First-decision FQE predictions are positive in 99.5–100%
   of termination states while mean observed discounted gain is negative; however
   only 51–63% of predicted-positive states have negative observed discounted gain
   — **the earlier "97–99.7% misjudgment" claim is not supported**.
   `h_data==0` is not sufficient: A3 Walker remains catastrophic without
   termination. The better boundary is an irreversible loss-of-stability basin;
   HR-Search is only a diagnostic heuristic.

## Honest positioning

- This is a **pre-registered empirical/mechanistic analysis** of offline test-time
  search, not a new universal method. RATSB2 is a conservative safety device;
  HR-Search is a simple diagnostic heuristic invalidated by A3.
- Current evidence: 3 MuJoCo-medium tasks only; no CQL/IDQL/SfBC-trained critics
  or non-motion-control task family (AntMaze) yet.
- Target realistic: TMLR / RLC (Empirical) / ECAI / ECML-PKDD after Phase 1 and
  careful writing. CCF-A main requires Phase 2 (CQL + IDQL/SfBC + AntMaze).

## Route decision requested

- **Route A**: stop experiments; write the empirical/mechanistic paper from
  Phase 1. Recommended if time is limited.
- **Route B**: proceed with Phase 2 (conservative CQL critic + modern baselines
  IDQL/SfBC + AntMaze; ~2–3 weeks). Not started without user decision.

## Artifact map

```text
STAGE133_SCORER_PROTOCOL.md / STAGE133_SCORER_RESULTS.md       Step 1.1
STAGE133_BASELINES_RESULTS.md                                  Step 1.2 baselines
STAGE133_12K_RESULTS.md                                        Step 1.2 12k checks
STAGE133_DYNAMICS_RESULTS.md                                   Step 1.3
docs/results/stage133_{scorer,baselines,12k,dynamics}/
```

Commits: protocol `79d7fb9`; Step1.1 `a3c0c98`; Step1.3 `aa4211c`;
Step1.2 baselines `64f7ba4`; 12k `f329523`.
