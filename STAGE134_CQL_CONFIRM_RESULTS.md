# Stage 13.4 CQL α=0.1 confirmation (Hopper dev seeds 84–89)

2026-12-30 · dev Hopper 6 seeds · 100k FQE · plain vs CQL α=0.1 · 64 starts/model ·
16-takeover scorer window · paired bootstrap 20,000.

## Results (Δ vs B; B = 3216.9)

| Scorer arm | plain FQE | CQL α=0.1 |
|---|---:|---:|
| F16_mean | **−860.9 [−1283.5,−462.3]**, 0/6 | **+59.4 [−35.8,202.3]**, 4/6 |
| F16_minQ | −535.1 [−907.6,−230.7], 0/6 | −18.2 [−128.1,84.6], 3/6 |
| F16_lcb2 | −505.5 [−831.2,−220.7], 0/6 | +15.5 [−82.4,128.4], 2/6 |
| A16_lcb2 | −462.1 [−810.1,−156.8], 0/6 | −3.1 [−102.1,102.2], 2/6 |
| F16_soft | −493.9 [−824.8,−171.1], 1/6 | +37.4 [−49.1,163.5], 4/6 |

## Reading

- **CQL α=0.1 eliminates the Hopper F16_mean collapse on dev 6 seeds**:
  −860.9 → +59.4; minQ/lcb2/A16/soft also move from strongly negative to around
  B (all CIs cross zero).
- **No significant positive gain claim** yet: all CQL CIs cross 0; this is a
  safety/neutrality result on Hopper dev.
- Caveats: Hopper dev only; Q values/ens_std remain inflated vs plain; no
  Walker/HC, no Holdout yet. CQL Holdout Hopper (96–107, 12 seeds, α=0.1)
  training was launched 00:55; results pending.
- AntMaze IQL gate is still running (~330k/1M).

## Files

```text
STAGE134_CQL_CONFIRM_RESULTS.md
docs/results/stage134_cql_confirm/cql_confirm.csv
runs/stage134_cql_confirm/...
checkpoints/stage134_cql/alpha01/fqe_hopper_s{84..89}.pt
```
