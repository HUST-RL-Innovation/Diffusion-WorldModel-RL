# Stage 13.2 Gate 4B — 12k IQL Holdout (96–107) dense1 TR16 (partial Phase C)

2026-12-28 · 12 unseen seeds ×2 tasks =24 new 12k IQL actors + 24 5-member FQE
ensembles (100k) · 64 starts/model · HR-Search on h_data>0 is TR16 · protocol
[STAGE132_GATE4B_PROTOCOL.md](STAGE132_GATE4B_PROTOCOL.md)

## Results

| Cell | B | TR16 | Δ vs B [95% CI] | wins |
|---|---:|---:|---:|---:|
| Hopper 12k | 889.4 | 899.8 | +10.4 [−24.3, 44.3] | 7/12 |
| Walker 12k | 1949.3 | 2144.0 | **+194.7 [−76.5, 508.3]** | 9/12 |

## Reading

- **No 12k Holdout positive claim**: both 95% CIs cross 0. Walker point estimate
  is positive (+194.7, 9/12), Hopper neutral (+10.4). No collapse.
- The dev 12k dense1 result (RATSB2 +307.6) **did not replicate** under the frozen
  TR16 HR rule on the 12-seed Holdout; report this honestly. Walker trend is
  directionally consistent but weaker; Hopper essentially neutral.
- 12k FQE/WM/DDPM assets are now complete for Hopper/Walker IQL; this is only a
  secondary Phase C check.
- **Phase C is incomplete**: TD3+BC Holdout (12k+200k), HalfCheetah IQL Holdout
  (12k+200k), Family A 5-cell causal matrix, and HR-Search 200k dense1 Family B
  have not been trained/evaluated. Do not call Gate 4B passed.

## Files

```text
STAGE132_GATE4B_12K_RESULTS.md
docs/results/stage132_gate4b_12k/*.json
checkpoints/stage130_holdout_12k/{iql,diff,world_done}_*.pt
checkpoints/stage132_holdout12k_ens/fqe_*.pt
runs/stage132_gate4b/12k_{hopper,walker}_tr16_dense1/...
```
