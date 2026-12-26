# Stage 13.0 Phase 3B-2 — medium-replay results (dev seeds 84–89)

2026-12-26/27 · 6 seeds ×2 tasks · D4RL v2 medium-replay · 64 starts · RATSB2 β=0.6

## Verdict

**RATSB2 is positive in point estimate on every medium-replay protocol and does not
collapse at dense1, but no 95% CI lower bound exceeds zero (6 seeds).** This is the
best positive signal so far for the multimodal main arena, but still a **safety +
positive-trend** result, not a statistically positive gain claim.

## Data / models

D4RL v2 HDF5 (official rail mirror): hopper/walker medium-replay; 402k / TBD
transitions; seeds 84–89 fresh IQL 200k, done WM 30k, DDPM 50k, 5-member FQE 100k.
B returns are much lower than medium: Hopper **790.7**, Walker **1697.6**.

## Results (Δ vs B; paired bootstrap 20,000; 6 models/task ×64 starts)

| Protocol | Hopper Δ [95% CI] | Hopper wins | Walker Δ [95% CI] | Walker wins |
|---|---:|---:|---:|---:|
| standard | **+40.8 [−112.5, 201.5]** | 3/6 | **+174.4 [−72.3, 439.3]** | 4/6 |
| dense5 | **+54.4 [−90.8, 213.8]** | 3/6 | **+182.2 [−92.3, 455.6]** | 5/6 |
| dense1 | **+11.2 [−135.5, 151.1]** | 4/6 | **+239.2 [−69.5, 577.8]** | 5/6 |

All six protocol/task contrasts are positive in point estimate; all CIs include 0.
No dense1 collapse; dense1 is even the largest Walker point estimate (+239.2).
6 seeds give wide CIs; a 12-seed run is required for a CI>0 claim.

## Z-score / headroom evidence

Standard RATSB2 β=0.6:

| Task | z mean | z>1.5 | override rate | cooldown skips |
|---|---:|---:|---:|---:|
| Hopper medium-replay | **1.11** | **22.3%** | 39.4% | 9.7 |
| Walker medium-replay | 0.38 | 3.2% | 24.8% | 6.9 |

Compare medium (seeds84–89, earlier): Hopper z mean 0.27, z>1.5 0.44%; Walker 0.30,
0.65%. **Hopper medium-replay now shows the predicted heavier Z tail** (1.11, 22.3%
z>1.5), and RATSB2 overrides at 39%; this is the strongest support so far for the
headroom/SNR hypothesis. Walker has a moderate shift and a positive point estimate.
The Stage 1 Hopper separation concern was on single-peak medium; medium-replay now
separates for Hopper.

## Interpretation

- This matches the roadmap prediction that medium-replay is a better positive-gain
  arena: B is far from the dataset optimum and RATSB2 activates 25–39% of the time.
- The point estimates are substantial (Walker +174/+182/+239; Hopper +41/+54/+11),
  but with 6 seeds the CIs are wide and cross zero. Do not claim significance yet.
- Gate 3 (holdout 96–107 medium) remains **SAFETY-ONLY**; medium-replay is a dev
  pilot, not yet a holdout/task generalization.
- HalfCheetah training is running; TD3+BC and 12-seed medium-replay remain open.

## Files

```text
STAGE130_STAGE2_MR_RESULTS.md
docs/results/stage130_rats_mr/{200k_standard,200k_dense5,200k_dense1}.json
runs/stage130_rats_mr/...
checkpoints/stage130_{mr,ens_mr}/...
```
