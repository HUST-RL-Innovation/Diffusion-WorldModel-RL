# Stage 13.4 CQL α=0.1 — Walker / HalfCheetah dev tradeoff (84–89)

2026-12-30 · zero retraining for evaluation; CQL FQE 100k (5 members, K=10,
α=0.1) on existing 200k IQL dev actors, Walker & HalfCheetah, seeds 84–89 ·
16-takeover short window · paired bootstrap 20,000 (6 models×64 starts) ·
exploratory tradeoff (no Holdout, no multiple-comparison claim).

## Results (Δ vs B; CQL vs plain FQE)

### Walker (B = 6044.6)

| Scorer | plain FQE | CQL α=0.1 |
|---|---:|---:|
| F16_mean | **−789.1 [−1226.8,−363.1]** | −105.0 [−267.4,43.3] |
| F16_minQ | −372.2 [−693.1,−87.6] | −24.9 [−130.5,77.4] |
| F16_lcb2 | −338.7 [−579.3,−117.3] | −101.3 [−237.4,−14.4] |
| A16_lcb2 | −319.5 [−611.8,−72.1] | −66.3 [−198.0,34.0] |
| F16_soft | −410.9 [−709.3,−156.5] | −279.6 [−519.0,−92.9] |

CQL cuts Walker F16_mean collapse by ~684 points; lcb2/A16/minQ become closer to
B but still negative point estimates; CIs mostly cross zero. It **does not fully
eliminate** Walker collapse on dev.

### HalfCheetah (B = 5057.9)

| Scorer | plain FQE | CQL α=0.1 |
|---|---:|---:|
| F16_mean | −15.5 [−55.6,21.0] | **−39.6 [−68.8,−10.2]** |
| F16_minQ | −2.7 [−29.2,24.3] | **−44.6 [−80.2,−9.4]** |
| F16_lcb2 | −15.4 [−44.4,13.4] | −33.8 [−76.7,1.0] |
| A16_lcb2 | −22.6 [−57.3,9.0] | **−33.2 [−61.5,−4.0]** |
| F16_soft | −36.7 [−76.3,0.1] | **−79.2 [−111.4,−48.1]** |

In the 16-step short window, plain FQE is near-neutral on HC; CQL becomes
significantly negative (F16_mean −39.6). This is the **conservative-vs-return
tradeoff**: CQL reduces termination collapse but costs non-termination returns.
(The HC dense1 F_H0 +1028 positive scaling result was measured in the full
episode dense1 setting; CQL's effect there remains to be tested.)

## Summary

- CQL α=0.1 is a **Hopper-specific strong safety fix** (dev 6-seed and Holdout
  12-seed), a **partial Walker mitigation**, and costs **HC short-window return**.
- It is **not a universal improvement**; alpha=0.1 selected via Hopper pilot,
  and no further tuning was done.
- Next: full dense1 CQL-vs-plain on HC/Walker Holdout if pursuing CCF-A; and
  IDQL/SfBC comparison. AntMaze gate remains invalid due env mismatch.

## Files

```text
STAGE134_CQL_TRADEOFF_RESULTS.md
docs/results/stage134_cql_task/cql_task.csv
checkpoints/stage134_cql/alpha01/fqe_{walker,halfcheetah}_s{84..89}.pt
runs/stage134_cql_task_eval/...
```
