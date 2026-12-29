# Stage 13.4 Step 2.1 — CQL conservative FQE pilot (Hopper dev 84–85)

2026-12-30 · pre-registered in [STAGE134_PHASE2_PROTOCOL.md](STAGE134_PHASE2_PROTOCOL.md)
· dev Hopper seeds 84–85 · 100k FQE · 5 members · K=10 uniform CQL actions ·
64 starts/model · 16-takeover short window · no Holdout yet.

## Implementation

Added standard CQL conservative penalty to `train_fqe_ensemble.py`:

- uniform random actions on [-1,1] (K=10);
- per-member `logsumexp(Q_random) − Q_data` mean added to TD loss with weight α;
- plain FQE (α=0) unchanged; validation remains plain TD.

## Alpha pilot result (Δ vs B; 95% CI)

Player B mean = 2946.2.

| α | F16_mean | F16_minQ | F16_lcb2 | A16_lcb2 | F16_soft | final Q mean | ens_std |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain | −476.2 [−890.1,−176.0] | −334.0 | −494.3 | −433.1 | −397.2 | ~360 | ~0.45 |
| **0.1** | **+108.7 [−35.8,404.7]** | **+17.8** | **+78.8** | **+46.8** | **+89.5** | 761 | 13.4 |
| 1.0 | +66.6 [−85.8,310.2] | +84.4 | +37.2 | +30.0 | +91.4 | 4367 | 97.1 |
| 5.0 | +152.0 [−0.5,475.6] | +210.3 | +75.9 | +122.1 | +7.7 | 20315 | 456.6 |

- **All three α pass the pre-registered Hopper pilot criterion** (reduction in
  F16_mean collapse >200; F16_lcb2 not worse). Plain F16_mean −476 becomes
  +109/+67/+152.
- **Selected α = 0.1** as smallest passing α and least aggressive (α=1/5 show
  severe Q inflation: 4.4k/20.3k vs plain ~0.36k; α=1/5 TD loss also diverged to
  hundreds/thousands). This is a transparent tie-break added before confirmation:
  selection based on smallest α passing and lowest Q-scale distortion, not on
  Holdout outcomes.
- Caveats: 2-seed dev pilot only; CQL Q scale/ens_std are much larger than plain;
  no Walker/HC holdout yet; no claim of success. Confirm seeds 86–89 with α=0.1
  was launched at 00:28 (4 GPUs), results pending.

## Files

```text
STAGE134_CQL_PILOT_RESULTS.md
docs/results/stage134_cql_pilot/cql_alpha_pilot.csv
runs/stage134_cql_eval/{raw,summary}/...
checkpoints/stage134_cql/alpha{01,1,5}/...
```
