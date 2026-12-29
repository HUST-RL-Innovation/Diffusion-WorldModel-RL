# Stage 13.3 Step 1.2 — 12k Holdout checks (RATSB2 and F_H0)

2026-12-29 · 12k IQL Holdout assets (`stage130_holdout_12k` + `stage132_holdout12k_ens`) ·
Hopper/Walker, seeds 96–107, 64 starts/model · zero retraining.
RATSB2: β=0.6, DDPM budget 2, TR+DDPM pool, cooldown 5.

## Results (Δ vs B; paired bootstrap, 20,000)

| Cell | B | Condition | Return | Δ [95% CI] | wins |
|---|---:|---|---:|---:|---:|
| Hopper 12k | 889.4 | **RATSB2 standard** | 1038.6 | **+149.2 [80.8, 235.1]** | **12/12** |
| Hopper 12k | 889.4 | **RATSB2 dense1** | 1114.4 | **+225.0 [126.7, 338.3]** | **12/12** |
| Hopper 12k | 889.4 | F_H0 dense1 | 205.7 | −683.7 [−838.2, −528.2] | 0/12 |
| Hopper 12k | 889.4 | TR16 dense1 (earlier) | 899.8 | +10.4 [−24.3, 44.3] | 7/12 |
| Walker 12k | 1949.3 | RATSB2 standard | 1959.9 | +10.5 [−154.9, 198.1] | 4/12 |
| Walker 12k | 1949.3 | RATSB2 dense1 | 2090.9 | +141.6 [−30.8, 320.7] | 9/12 |
| Walker 12k | 1949.3 | F_H0 dense1 | 156.8 | −1792.5 [−2237.4, −1361.5] | 0/12 |
| Walker 12k | 1949.3 | TR16 dense1 (earlier) | 2144.0 | +194.7 [−76.5, 508.3] | 9/12 |

## Reading

- **Hopper 12k RATSB2 is significantly positive on Holdout** at both standard
  (+149.2, 12/12) and dense1 (+225.0, 12/12). The dev 12k RATSB2 gain (+307.6)
  partially replicates; **TR16 alone did not** (+10.4 on Holdout).
- **Walker 12k** RATSB2 dense1 is +141.6 (9/12) with CI crossing 0; standard
  +10.5 ns. Directionally weakly positive, not confirmatory.
- **F_H0 collapses at 12k** in both tasks (Hopper −683.7, Walker −1792.5), so the
  h_data==0 route is not valid for undertrained policies.
- **Implication**: the 12k positive result depends on the global DDPM/dual-authority
  budget (RATSB2), not local TR16; this revives a limited 12k claim for Hopper
  under RATSB2, while the frozen HR-Search (TR16) fails to capture it.
- No new holdout claim beyond these pre-registered-style diagnostic checks;
  12k standard/dense1 outputs are from the same Holdout seeds 96–107.

## Files

```text
STAGE133_12K_RESULTS.md
docs/results/stage133_12k/*.json
runs/stage133_12k/...
```
