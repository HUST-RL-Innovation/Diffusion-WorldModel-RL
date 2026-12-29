# Stage 13.3 Step 1.2 — Holdout dense1 baseline alignment (96–107)

2026-12-29 · zero retraining · 5 cells ×12 unseen seeds ×64 starts · baseline
evaluation arms F_H0/F_H2/L_H0/L_H2 plus HR-Search TR16 on the four termination
cells; HC TR16 additionally. Paired bootstrap 20,000; descriptive table (not a
confirmatory family; no Holm claim).

## Results (mean return; Δ vs B, 95% CI)

| Cell | B | F_H0 | F_H2 | L_H0 | L_H2 | TR16 (HR) |
|---|---:|---:|---:|---:|---:|---:|
| Hopper IQL | 2837.5 | 292.8 (−2544.7) | 219.9 (−2617.6) | 1696.1 (−1141.4) | 1118.0 (−1719.5) | **2980.0 (+142.5)** |
| Walker IQL | 6039.7 | 384.2 (−5655.5) | 226.1 (−5813.6) | 5572.8 (−466.9) | 5559.4 (−480.2) | **6065.3 (+25.7)** |
| Hopper TD3+BC | 2830.1 | 245.3 (−2584.7) | 211.7 (−2618.4) | 1617.3 (−1212.8) | 1098.4 (−1731.7) | **3002.7 (+172.6)** |
| Walker TD3+BC | 6026.5 | 417.9 (−5608.7) | 143.3 (−5883.2) | 5552.4 (−474.1) | 5490.0 (−536.5) | **6029.4 (+2.8)** |
| HalfCheetah IQL | 5042.5 | **6071.0 (+1028.5)** | 4338.1 (−704.4) | **5663.2 (+620.7)** | **5814.5 (+772.0)** | **5224.1 (+181.6)** |

All CIs/wins in `docs/results/stage133_baselines/stage133_dense1_baselines.csv`.

## Reading

- **Termination cells**: unconstrained F_H0, F_H2, L_H0, L_H2 all collapse
  massively (Hopper F_H0/F_H2 ≈ −2550/−2620; Walker F_H0/F_H2 ≈ −5600/−5800).
  Even nearest-4 L_H0/L_H2 remain significantly negative (Hopper −1141/−1720;
  Walker −467/−480). **TR16 (HR-Search)** is the only arm that preserves safety
  on Hopper/Walker (positive or neutral).
- **HalfCheetah**: F_H0 strongest +1028.5; L_H2 +772.0; L_H0 +620.7; TR16
  +181.6; F_H2 **−704.4** (collapses even without termination). Confirms the
  HC positive scaling and the H2-WM harm.
- The previously missing Holdout dense1 matrix is now filled; Holdout baselines
  align with the dev pattern. **HR-Search's h_data==0 route is still invalidated
  by A3 Walker no-termination**; it is a diagnostic heuristic, not a universal
  method.
- 12k RATSB2/F_H0 Holdout checks are running separately (not in this table).

## Files

```text
STAGE133_BASELINES_RESULTS.md
docs/results/stage133_baselines/{stage133_dense1_baselines.csv,stage133_dense1_models.csv,driver.log}
runs/stage133_baselines/...
```
