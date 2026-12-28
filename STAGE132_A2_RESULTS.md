# Stage 13.2 Phase A2 — missing dense1 baseline cells (zero retraining)

2026-12-28 · existing 24 dev models (seeds 84–89) · 64 standard starts per model ·
6 seeds/task · no retraining · per-node ≤4 tasks.

## Results (Δ vs B; paired bootstrap 20,000)

| Cell | B | Arm | Δ vs B [95% CI] | wins |
|---|---:|---|---:|---:|
| Hopper IQL | 3216.9 | L_H0 | **−1324.8 [−1803.3, −784.4]** | 0/6 |
| Walker IQL | 6044.6 | L_H0 | **−287.0 [−486.3, −92.7]** | 1/6 |
| HalfCheetah IQL | 5057.9 | **L_H0** | **+595.1 [555.2, 630.8]** | 6/6 |
| Hopper TD3+BC | 3191.2 | L_H0 | **−1340.7 [−1862.9, −726.1]** | 0/6 |
| Hopper TD3+BC | 3191.2 | L_H2 | **−1936.5 [−2322.6, −1470.3]** | 0/6 |
| Walker TD3+BC | 6047.0 | L_H0 | **−343.5 [−527.4, −196.6]** | 0/6 |
| Walker TD3+BC | 6047.0 | L_H2 | **−219.1 [−351.5, −103.3]** | 0/6 |
| Walker TD3+BC | 6047.0 | **F_H2** | **−5917.9 [−6006.8, −5804.9]** | 0/6 |

## Reading

- **HalfCheetah IQL**: L_H0 is strongly positive (+595.1, 6/6), below F_H0
  (+937.5) and L_H2 (+803.4); all non-termination direct/local variants are positive.
- **Termination tasks**: nearest-4 locality with H=0 is **not sufficient** for
  safety — Hopper IQL −1324.8, Hopper TD3 −1340.7, Walker IQL −287.0, Walker TD3
  −343.5, all significantly negative. L_H2 is also negative on TD3 Hopper −1936.5
  and Walker −219.1.
- TD3 Walker L_H2 was not significantly positive; the strong positive L_H2 result
  earlier belongs to HC only (+803.4).
- TD3 Walker F_H2 −5917.9 matches F_H0 −5774.9 (both catastrophic collapse).
- Thus **termination risk is the dominant boundary**; local distance alone does not
  recover it, while K-reduction/spacing/anchor fallback remain necessary. These are
  zero-retrain baselines; no new holdout claim.

## Files

```text
STAGE132_A2_RESULTS.md
docs/results/stage132_a2/*.json
runs/stage132_a2/{hopper_iql_L_H0,walker_iql_L_H0,hc_iql_L_H0,
  td3_hopper_L_H0,td3_walker_L_H0,td3_walker_F_H2,td3_hopper_L_H2,td3_walker_L_H2}/...
```
