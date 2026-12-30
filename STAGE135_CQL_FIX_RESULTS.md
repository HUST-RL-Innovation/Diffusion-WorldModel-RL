# Stage 13.5 Task 1 — calibrated CQL frontier and dense1 tradeoff

2026-12-30/31 · branch `stage13.5-cql-fix` · fixed scaled-space CQL
(Stage 13.5 audit) · Hopper/Walker/HalfCheetah IQL 200k actors ·
six dev seeds 84–89 · Hopper Holdout 96–107 · short-window 16 takeover steps
and dense1 F_H0 (32 DDPM proposals, argmax mean-FQE, full episode) ·
paired two-level bootstrap, 20,000.

## 1. Calibration gate (Hopper s84)

See `STAGE135_CQL_CALIBRATION_RESULTS.md`. Plain 100k q_mean=363.985,
TD RMSE=0.608. Two forms/alphas passed the strict 100k gate
(`val_q_mean ≤ 1.05×plain` and `val_td_rmse ≤5`):

| Form / α | q_mean | q/plain | TD RMSE | q_rand | gap | final gate |
|---|---:|---:|---:|---:|---:|---|
| margin 0.01 | 374.60 | 1.029× | 0.781 | 358.41 | 15.5 | PASS |
| cql_h 0.02 | 374.67 | 1.029× | 0.878 | 363.43 | 10.6 | PASS |

`margin 0.05` (1.053×), `margin 0.2/1.0`, and `cql_h 0.1` (1.082× at 45k)
failed the non-inflation gate and were not used for rollout claims. This
removes the 2×–70× Q inflation / TD blow-up of the retracted Stage 13.4 CQL
runs.

## 2. Dev short-window scorer results (seeds 84–89)

`Δ vs B` over 6 models ×64 starts; CQL−plain is paired on the same starts.
Both calibrated alphas were run on all three dev tasks.

| Task | Scorer | plain Δ vs B | margin 0.01 Δ vs B | margin CQL−plain | cql_h 0.02 Δ vs B | cql_h CQL−plain |
|---|---|---:|---:|---:|---:|---:|
| Hopper | F16_mean | −860.9 [−1279.7,−462.2] | −122.9 [−277.3,22.0], 1/6 | **+737.9 [327.0,1173.9], 6/6** | −210.8 [−453.2,−1.1] | **+650.1 [332.7,1011.4], 6/6** |
| Hopper | F16_lcb2 | −505.5 [−831.0,−218.9] | +41.3 [−39.2,154.5] | +546.8 [279.7,851.7], 6/6 | −21.6 [−122.1,68.5] | +483.9 [206.9,805.8], 6/6 |
| Walker | F16_mean | −789.1 [−1225.3,−364.2] | −75.3 [−230.5,72.7], 1/6 | **+713.8 [347.9,1124.2], 6/6** | −125.8 [−311.5,12.8], 2/6 | **+663.3 [247.2,1112.5], 5/6** |
| Walker | F16_lcb2 | −338.7 [−583.5,−116.8] | −98.1 [−242.6,27.8] | +240.5 [56.9,461.3], 6/6 | −61.1 [−155.3,28.7] | +277.6 [79.8,512.4], 6/6 |
| HalfCheetah | F16_mean | −15.5 [−54.7,21.5] | −37.8 [−94.8,1.7], 0/6 | −22.4 [−92.9,31.0], 3/6 | −5.9 [−32.7,21.7], 3/6 | +9.5 [−27.0,50.0], 4/6 |
| HalfCheetah | F16_lcb2 | −15.4 [−44.5,13.1] | −5.6 [−36.1,26.0] | +9.8 [−19.7,42.8], 5/6 | −17.1 [−73.0,20.5] | −1.6 [−60.3,39.1], 3/6 |

- **Hopper/Walker short-window collapse is largely removed by margin 0.01**:
  F16_mean improves by +737.9/Hopper and +713.8/Walker vs plain FQE, 6/6
  models on each. CQL is still slightly below B in point estimate (Hopper
  −122.9, Walker −75.3), and both CIs cross zero: this is harm reduction,
  not a significant improvement over B.
- **HalfCheetah short-window cost is small**: margin F16_mean −37.8 (CI
  crosses 0; CQL−plain −22.4); cql_h F16_mean −5.9 (CI crosses 0; CQL−plain
  +9.5), lcb2 −17.1. F16_soft is the only HC margin arm with a CI below zero
  (−31.9 [−63.2,−1.8]).
- **cql_h 0.02 shows the same pattern**: Hopper F16_mean −210.8 (CI excludes
  zero at −1.1; CQL−plain +650.1, 6/6), Walker F16_mean −125.8 (CI crosses 0;
  CQL−plain +663.3, 5/6), HC F16_mean −5.9 (neutral), dense1 collapse
  persists on Hopper/Walker (§3). It is slightly weaker than margin on the
  Hopper/Walker short-window F16_mean arm.

## 3. Dev dense1 F_H0 (full episode)

| Task | plain F_H0 | plain Δ vs B | margin .01 F_H0 (Δ vs B) | cql_h .02 F_H0 (Δ vs B) | margin CQL−plain | cql_h CQL−plain |
|---|---:|---:|---:|---:|---:|---:|
| Hopper | 286.0 | −2930.9 [−3292.2,−2512.2] | 1559.2 (**−1657.7 [−1994.4,−1287.6]**, 0/6) | 1422.7 (**−1794.2 [−2097.0,−1432.5]**, 0/6) | **+1273.2 [1098.4,1473.7], 6/6** | **+1136.7 [1032.1,1239.8], 6/6** |
| Walker | 273.8 | −5770.8 [−5850.0,−5679.9] | 1316.3 (**−4728.3 [−5200.9,−4261.3]**, 0/6) | 642.8 (**−5401.8 [−5696.7,−5075.9]**, 0/6) | **+1042.5 [597.2,1491.3], 6/6** | **+369.0 [98.2,668.3], 5/6** |
| HalfCheetah | 5995.4 | **+937.5 [839.1,1028.2]** | 6189.7 (**+1131.8 [1086.8,1177.8]**, 6/6) | 6170.9 (**+1113.1 [1046.6,1162.5]**, 6/6) | **+194.3 [123.9,277.9], 6/6** | **+175.6 [58.6,282.0], 6/6** |

**Key tradeoff:** calibrated CQL improves collapse magnitudes on Hopper/Walker
dense1 by ~1000–1300 but both remain catastrophically negative (0/6 models
better than B; every episode unsafe). It does **not** solve full-episode
collapse. `cql_h 0.02` is slightly weaker than margin on Walker dense1
(+369 vs +1042) and similar on Hopper. In contrast, the previously reported
HalfCheetah dense1 destruction
does **not** replicate: calibrated margin 0.01 preserves and slightly increases
the HC positive scaling (+937.5 → +1131.8; CQL−plain +194.3, 6/6); cql_h 0.02
does the same (+1113.1; CQL−plain +175.6, 6/6). That old
“CQL destroys HC dense1” result was the 10× raw-Q/upward-inflation bug, not
true CQL.

## 4. Hopper Holdout 96–107 (12 unseen seeds)

Short-window (16 takeover steps):

| Scorer | plain FQE | margin .01 | margin CQL−plain |
|---|---:|---:|---:|
| F16_mean | 2118.0 (−719.5 vs B) | **2852.5 (+15.0 [−104.9,140.7])** | **+734.5 [387.1,1148.6], 12/12** |
| F16_minQ | 2464.2 (−373.3) | 2909.0 (+71.5 [−17.9,171.4]) | +444.7 [203.5,710.5], 11/12 |
| F16_lcb2 | 2601.5 (−236.0) | 2896.7 (+59.2 [−59.1,189.0]) | +295.2 [101.6,518.2], 10/12 |
| A16_lcb2 | 2609.6 (−227.9) | 2899.6 (+62.1 [−40.6,175.9]) | +290.0 [103.2,513.5], 9/12 |
| F16_soft | 2431.2 (−406.3) | 2908.7 (+71.2 [−28.7,180.8]) | +477.4 [214.8,770.2], 11/12 |

B = 2837.5. On the unseen 12 seeds, margin 0.01 removes the plain-FQE
short-window collapse and beats plain FQE on F16_mean in 12/12 models; all
arms reach B-level but CQL-vs-B CIs cross zero (no positive-gain claim).
Dense1 Holdout F_H0: plain 292.8 (Δ−2544.7) → margin 1425.8
(Δ−1411.7 [−1788.2,−1025.2]); CQL−plain +1133.0 [997.3,1271.4]; still
catastrophic. The Hopper short-window/dense1 split replicates on Holdout.

## 5. Scope and interpretation

- **Selected calibrated alphas:** margin 0.01 and cql_h 0.02, both completed
  on all three dev tasks. Hopper Holdout was run for margin 0.01 only; cql_h
  0.02 Holdout and cql_h Holdout dense1 were not run (scope).
- **No significant positive gain over B** for any Hopper/Walker CQL arm;
  the result is a large reduction of the scorer-induced collapse relative to
  plain FQE, with CIs crossing zero vs B on dev. Holdout CQL−plain is robust
  (12/12, CI excludes zero).
- **Calibrated CQL is not a dense1 solution.** On Hopper/Walker dense1 the
  collapse survives; on HalfCheetah dense1 it is harmless and slightly
  beneficial. Therefore the old “conservative–return tradeoff” framing is
  replaced by a sharper one: *short-window safety is achievable with a
  calibrated conservative critic without sacrificing HalfCheetah; full-episode
  safety is not.*
- The calibrated gate only admits mild conservatism (gap 10–16); stronger
  margin 0.05 / cql_h 0.1 fail the Q-inflation gate. Whether a different
  penalty family can be both calibrated and strong enough for dense1 is open.
- The old Stage 13.4 CQL scalar table remains retracted; new calibrated
  results happen to replicate the qualitative Hopper short-window and Walker
  short-window mitigation (old CQL Holdout F16_mean +50.4 vs new +15.0;
  old Hopper dense1 −1599.6 vs new −1657.7), but not the HC dense1
  destruction.

## Files

```text
STAGE135_CQL_FIX_RESULTS.md
STAGE135_CQL_CALIBRATION_RESULTS.md
STAGE135_ERRATA_AND_AUDIT.md
docs/results/stage135_cql_short/cql_short.csv
docs/results/stage135_cql_short/cql_short_cqlh_full.csv
docs/results/stage135_cql_short/cql_short_cqlh_hopper.csv
docs/results/stage135_cql_dense/cql_dense1.csv
docs/results/stage135_cql_dense/cql_dense1_cqlh_full.csv
docs/results/stage135_cql_dense/cql_dense1_cqlh_hopper.csv
docs/results/stage135_cql_dense/cql_dense1_holdout.csv
docs/results/stage135_cql_holdout/cql_holdout.csv
docs/results/stage135_cql_calib/{cql_calib_30k,margin_a0.01_hopper_s84_100k,cqlh_a0.02_hopper_s84_100k}.csv
checkpoints/stage135_cql/{margin_a0.01,cqlh_a0.02}/...
runs/stage135_cql_short/... runs/stage135_cql_dense/... runs/stage135_cql_holdout/...
```
