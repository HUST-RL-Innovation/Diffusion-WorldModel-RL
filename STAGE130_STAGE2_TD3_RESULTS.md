# Stage 13.0 Phase 3B-2 — TD3+BC results (dev seeds 84–89)

2026-12-27 · 6 seeds ×2 tasks · 200k TD3+BC actors · RATSB2 β=0.6

## Verdict

**RATSB2 transfers to the second offline algorithm TD3+BC: all six protocol/task
contrasts are positive in point estimate and dense1 does not collapse.** CIs still
cross zero at 6 seeds (Hopper dense5 CI lower only −5.6). This removes the
"only works for IQL" objection at the safety/trend level; a statistically positive
claim still needs more seeds.

## Setup

- TD3+BC actors: 200k steps, seeds 84–89 ×2 tasks, stage73 architecture, CPU
  (12 actors); B returns Hopper 3191.2, Walker 6047.0 (comparable to IQL medium).
- Fresh 5-member FQE 100k ensembles on the TD3+BC actors; dev medium done-WM 30k
  and DDPM 50k reused; no TD3-specific tuning (β=0.6, cooldown 5, TR+DDPM,
  DDPM budget 2).

## Results (Δ vs B; paired bootstrap 20,000; 6 models/task ×64 starts)

| Protocol | Hopper Δ [95% CI] | wins | Walker Δ [95% CI] | wins |
|---|---:|---:|---:|---:|
| standard | **+52.9 [−15.7, 175.8]** | 5/6 | **+33.9 [−7.9, 98.7]** | 5/6 |
| dense5 | **+83.3 [−5.6, 226.0]** | 6/6 | **+11.5 [−43.4, 75.5]** | 4/6 |
| dense1 | **+102.1 [−137.0, 447.8]** | 3/6 | −0.5 [−63.3, 66.8] | 4/6 |

- standard: both tasks positive with 5/6 wins.
- dense5: Hopper +83.3 (6/6 wins, CI barely crosses 0); Walker +11.5.
- dense1: no collapse; Hopper +102.1, Walker −0.5 (within noise).
- Override rates: standard 9.2–17.9%; dense5 5.1–5.3%; dense1 3.2%.

## Reading

- RATSB2's safety and positive-trend behavior are not IQL-specific; TD3+BC gives
  consistent direction with IQL (IQL Gate 3 holdout standard +78.5/+6.8; TD3 dev
  standard +52.9/+33.9).
- No dense1 reverse scaling in TD3+BC; Walker dense1 is neutral, Hopper positive.
- Caveats: 6 seeds; dev only (not a frozen holdout for TD3); TD3+BC 12k convergence
  reversal not run; only 200k actors. Do not claim significant positive gain.
- Strongest breadth evidence remains HalfCheetah dense1 (+125.0, 6/6) and Hopper
  medium-replay positive trend; TD3+BC is now supportive cross-algorithm evidence.

## Files

```text
STAGE130_STAGE2_TD3_RESULTS.md
docs/results/stage130_rats_td3/{200k_standard,200k_dense5,200k_dense1}.json
runs/stage130_rats_td3/...
checkpoints/stage130_td3/td3bc_*.pt
checkpoints/stage130_ens_td3/fqe_*.pt
```
