# Stage 13.1 — HalfCheetah dense1 unconstrained baselines (dev 84–89)

2026-12-27 · 6 seeds · 64 starts · no retraining · models `stage130_hc` + existing
5-member FQE ensembles · per-node ≤4 tasks.

## Results (B = 5057.9)

| Method | Return | Δ vs B [95% CI] | wins |
|---|---:|---:|---:|
| B (direct IQL) | 5057.9 | — | — |
| **F_H2** (32 DDPM, 2-step WM) | 4067.6 | **−990.2 [−1731.6, −249.5]** | 1/6 |
| **F_H0** (32 DDPM, direct mean-FQE) | 5995.4 | **+937.5 [838.7, 1027.9]** | 6/6 |
| **L_H2** (nearest 4 DDPM, 2-step WM) | 5861.3 | **+803.4 [744.5, 841.2]** | 6/6 |
| RATSB2 (β=0.6, B_d=2) | 5182.8 | +125.0 [99.4, 150.9] | 6/6 |
| TR-only 16 | 5221.5 | +163.6 [136.2, 191.9] | 6/6 |
| TR-only 32 | 5243.8 | +186.0 [158.1, 214.2] | 6/6 |
| Unlimited | 5325.7 | +267.8 [234.6, 299.3] | 6/6 |

## Reading

- **HC dense1 is dominated by unconstrained local/direct search**: F_H0 (+937.5)
  and L_H2 (+803.4) are far above RATSB2 (+125.0), TR-only (+164/+186), and
  Unlimited (+268). The RATSB2 filter/budget/LCB gate is far too conservative in
  the no-termination regime.
- **H2 is harmful only when paired with global DDPM** (F_H2 −990.2); with nearest-4
  local DDPM proposals L_H2 is strongly positive (+803.4). Full-pool H2 is the
  catastrophic condition, not every H2 use.
- **F_H0** direct mean-FQE is the strongest HC dense1 method, confirming that WM
  multi-step rollouts are unnecessary (and harmful for F) on no-termination data.
- This also means the earlier "RATSB2 +125 positive scaling" should not be framed
  as a method win: naive direct-Q or local-H2 search far exceeds it on HC dense1.
- These are no-safety baselines; on Hopper/Walker they would collapse (previous
  F/L results), which is why RATSB2's safety remains meaningful only in the
  termination-risk regime.
- Remaining baseline gap: TD3+BC and MR unconstrained baselines; G0_L+cap2 still
  needs Twin-Q FQE checkpoints (not available for HC/TD3/MR without retraining).

## Files

```text
STAGE131_BASELINES_RESULTS.md
docs/results/stage131_baselines/{hc_dense1,hc_dense1_F_H0,hc_dense1_L_H2}.json
runs/stage131_baselines/...
scripts/stage130/{baseline_eval.py,baseline_eval.sbatch}
```
