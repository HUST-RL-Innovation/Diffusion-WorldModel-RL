# Stage 13.4 Step 2.1 — CQL α=0.1 Hopper Holdout (96–107)

2026-12-30 · 12 unseen Hopper actors · 100k CQL-FQE (5 members, K=10, α=0.1) ·
64 starts/model · 16-takeover scorer window · paired bootstrap 20,000 ·
comparison to Stage 13.3 Step 1.1 plain-FQE raw results on the same starts.

## Results (Δ vs B; B = 2837.5; 12 models ×64 resets)

| Scorer | plain FQE | CQL α=0.1 | CQL−plain [95% CI] |
|---|---:|---:|---:|
| F16_mean | **−719.5 [−1139.9,−369.0]** | **+50.4 [−52.0,157.6]** | **+769.9 [431.7,1174.1]**, 12/12 |
| F16_minQ | −373.3 [−643.3,−133.9] | +19.4 [−70.4,108.4] | +392.6 [171.7,644.5], 11/12 |
| F16_lcb2 | −236.0 [−464.8,−36.2] | +52.4 [−38.0,155.6] | +288.3 [106.1,507.0], 10/12 |
| A16_lcb2 | −227.9 [−460.6,−30.7] | **+103.8 [10.5,212.1]** | +331.7 [152.0,554.1], 11/12 |
| F16_soft | −406.3 [−715.8,−141.2] | +34.2 [−53.4,126.8] | +440.5 [192.1,735.2], 11/12 |
| F16_iqlQ | −473.2 [−730.0,−227.3] | −628.4 [−1025.7,−298.6] | −155.1 [−589.6,203.7] |
| R16 | +23.2 [−58.9,107.8] | +23.2 [−58.9,107.8] | 0 (identical) |

## Reading

- **CQL α=0.1 removes the plain-FQE Hopper collapse on the unseen 12-seed Holdout**:
  F16_mean −719.5 → +50.4; CQL−plain +769.9, 12/12. minQ/lcb2/A16/soft all go
  from negative to B-level or slightly positive; A16_lcb2's raw CI lower is +10.5
  (no pre-registered multiple-comparison family for this Step 2.1 comparison, so
  report as exploratory; do not call a confirmatory win).
- **IQL twin-Q remains bad** in CQL runs (−628.4) and R16 is unchanged by
  construction; the improvement is specifically from a conservative FQE critic.
- Caveats: Hopper only; no Walker/HC tradeoff frontier; CQL Q scale/ens_std are
  inflated vs plain; one alpha (0.1) and 100k FQE. Do not claim CQL universally
  solves test-time search.
- Follow-up (completed later in Phase 2): CQL α=0.1 was evaluated on Walker/HC
  and dense1, measuring the conservative-vs-return tradeoff; the AntMaze gate
  was evaluated and failed. Modern IDQL/SfBC and Holdout G4/L16 were not run.
  See `STAGE134_PHASE2_SUMMARY.md` and `STAGE134_ANTMAZE_GATE_RESULTS.md`.

## Files

```text
STAGE134_CQL_HOLDOUT_RESULTS.md
docs/results/stage134_cql_holdout/cql_holdout.csv
runs/stage134_cql_holdout_eval/...
checkpoints/stage134_cql_holdout/alpha01/...
```
