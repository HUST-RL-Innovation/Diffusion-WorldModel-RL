# Stage 13.5 Task 1 — CQL numerical-calibration gate (Hopper s84)

2026-12-30 · branch `stage13.5-cql-fix` · fixed scaled-space CQL in
`train_fqe_ensemble.py` · Hopper dev seed 84, 5-member FQE, 100k final check ·
plain reference: `checkpoints/stage130_ens_200k/fqe_hopper_s84.csv`
(100k `val_q_mean=363.985`, `val_td_rmse=0.608`, `ens_std=0.451`).

## Bug and fix

See `STAGE135_ERRATA_AND_AUDIT.md` for the full audit. In brief: Stage 13.4
computed the CQL penalty with raw `q_all` (10× scaled) and omitted `q_data`
from the logsumexp, causing unbounded upward Q inflation. Stage 13.5 computes
everything in `scaled_q_all` space using either:

- `margin`: `logsumexp([q_rand, q_data]) - q_data` per member (non-negative;
  `q_data` cannot be pushed up when `q_rand < q_data`);
- `cql_h`: scaled CQL(H) with uniform random + noisy data-policy actions,
  `logsumexp(concat) - log(2K) - q_data`.

Fixed validation diagnostics now log `val_q_rand_mean` and
`ood_gap = val_q_mean - val_q_rand_mean`.

## 30k quick screen

Gate used for screening: `val_q_mean ≤ 385` and `val_td_rmse ≤ 5.0`; strict
projected final constraint also shown against 1.05× plain-100k (`382.19`).

| Mode / α | q_mean | TD RMSE | q_rand | gap | quick ≤385 | ≤1.05×plain-100k |
|---|---:|---:|---:|---:|---|---|
| margin 0.01 | 360.7 | 1.18 | 351.0 | 8.8 | pass | pass |
| margin 0.05 | 383.3 | 1.52 | 355.8 | 26.4 | pass | fail (1.053×) |
| margin 0.2 | 430.2 | 2.38 | 381.6 | 47.6 | fail | fail |
| margin 1.0 | 554.0 | 4.56 | 490.0 | 63.5 | fail | fail |
| cql_h 0.005 | 353.4 | 1.07 | 349.3 | 3.2 | pass | pass |
| cql_h 0.02 | 360.7 | 1.06 | 352.3 | 7.5 | pass | pass |
| cql_h 0.1 | 382.1 | 1.38 | 361.0 | 20.0 | pass | borderline (1.0499×) |

## 100k final calibration

Final gate (pre-registered): `val_q_mean(CQL) ≤ 1.05 × val_q_mean(plain)` and
`val_td_rmse ≤ 5.0` (Hopper). Plain 100k q_mean = 363.985 → upper bound 382.19.

| Mode / α | steps | q_mean | q/plain | TD RMSE | q_rand | gap | final gate |
|---|---:|---:|---:|---:|---:|---:|---|
| margin 0.01 | 100k | 374.60 | 1.029× | 0.781 | 358.41 | 15.5 | **PASS** |
| cql_h 0.02 | 100k | 374.67 | 1.029× | 0.878 | 363.43 | 10.6 | **PASS** |
| cql_h 0.1 | 45k (stopped) | 393.81 | 1.082× | 1.286 | 370.81 | 22.2 | **FAIL** |
| margin 0.05 | 30k (stopped) | 383.30 | 1.053× | 1.520 | 355.79 | 26.4 | **FAIL** |

- `margin 0.01` and `cql_h 0.02` are the two calibrated alphas advanced to the
  3-task dev frontier. Both have q_mean within 3% of plain and normal TD RMSE,
  removing the 2×–70× inflation of Stage 13.4.
- `cql_h 0.1` is already past the 1.05× bound at 45k and was cancelled;
  `margin 0.05` was rejected at the 30k screen (1.053× plain-100k). Stronger
  conservative weights were not admitted into rollout evaluation.
- The calibrated gate permits only mild conservatism (ood gap 10–16 vs old
  buggy 400–1000+). This narrow range is itself a result: “more conservative”
  and “numerically calibrated” conflict under this fixed-α CQL form.

## Files

```text
STAGE135_CQL_CALIBRATION_RESULTS.md
docs/results/stage135_cql_calib/cql_calib_30k.csv
runs/stage135_cql_calib/summary/cql_calib.csv
checkpoints/stage135_cql_calib/...
checkpoints/stage135_cql/{margin_a0.01,cqlh_a0.02}/fqe_hopper_s84.{pt,csv}
```
