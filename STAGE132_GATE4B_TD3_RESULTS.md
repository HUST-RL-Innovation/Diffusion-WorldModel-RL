# Stage 13.2 Gate 4B — TD3+BC Holdout (96–107) dense1 HR-Search

2026-12-29 · 24 new TD3+BC 200k actors + 24 5-member FQE ensembles (100k) ·
64 starts/model · HR-Search on h_data>0 = **TR16** (local only, no DDPM).

## Results

| Cell | B | HR-Search (TR16) | Δ vs B [95% CI] | wins |
|---|---:|---:|---:|---:|
| Hopper TD3+BC | 2830.1 | 3002.7 | **+172.6 [11.7, 342.5]** | 9/12 |
| Walker TD3+BC | 6026.5 | 6029.4 | +2.8 [−51.3, 71.9] | 5/12 |

## Reading

- **Hopper TD3+BC** replicates a positive dense1 HR-Search gain on the 12-seed
  Holdout: +172.6, 95% CI lower 11.7, 9/12 seeds. No collapse.
- **Walker TD3+BC** is safe/neutral: +2.8, CI crosses zero.
- This is the first positive Family B cell for the frozen HR-Search rule
  (F_H0 for h=0, TR16 for h>0). It does not by itself establish Gate 4B; see
  remaining cells below.
- **Family-wise update (Gate 4B HR summary):** after Holm-Bonferroni over the
  pre-registered 5-cell Family B family, Hopper TD3+BC has p=.0354, Holm p=.1416
  (not Holm-significant). Its raw CI remains [10.7,339.6]. Do not call it a
  confirmatory win in the family-wise table; see `STAGE132_GATE4B_HR_RESULTS.md`.
- FQE ensembles are freshly trained on the TD3 Holdout actors; all 24 actors/FQE
  use the frozen medium-data WM/DDPM assets (data-only reuse).
- Family A (short-window causal 25-test matrix) and TD3 unconstrained baselines
  (F_H2/F_H0/L_H0/RATSB2) on Holdout are **not yet run**; HR-Search vs B is the
  pre-registered Family B endpoint. HalfCheetah IQL Holdout is training.

## Files

```text
STAGE132_GATE4B_TD3_RESULTS.md
docs/results/stage132_gate4b_td3/*.json
checkpoints/stage132_holdout_td3/{td3bc,diff,world_done}_*.pt
checkpoints/stage132_holdout_td3_ens/fqe_*.pt
runs/stage132_gate4b/td3_{hopper,walker}_tr16_dense1/...
```
