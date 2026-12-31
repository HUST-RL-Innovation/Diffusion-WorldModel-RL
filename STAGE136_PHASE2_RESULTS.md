# Stage 13.6 Phase 2 — MuJoCo 12-seed Holdout: calibrated CQL × structural controls

2026-12-31 · branch `stage13.6-ccfa` · pre-registered in
`STAGE136_MUJOCO_CQL_HOLDOUT_PROTOCOL.md` (commit `08c3ea4`) before any
Holdout result was read.  Seeds 96–107 (12 unseen), 3 tasks ×64 resets; paired
two-level bootstrap 20,000 (models and resets); two-sided 95% percentile CIs;
Holm-Bonferroni across the locked 18-test family, α=.05.  Complete tables:
`docs/results/stage136_cql_holdout_short/`, `.../stage136_cql_holdout_dense1/`,
`.../stage136_cql_holdout/{holm_family,holdout_fqe_calibration}.csv`.

## 1. FQE calibration gate — PASS 36/36

24 new CQL Holdout FQEs (Walker/HC 96–107) plus the 12 copied Hopper CQL FQEs
all pass `val_q_mean ≤ 1.05 × plain`, `val_td_rmse ≤ 15`, `ood_gap > 0`:
Hopper ratio 1.029–1.033, TD 0.71–0.87, gap 12.7–17.1; Walker ratio
1.016–1.020, TD 2.08–6.14, gap 48.9–59.1; HalfCheetah ratio 1.023–1.030,
TD 4.04–5.10, gap 38.9–49.2.  No seed was excluded.

## 2. Short-window F16_mean (Holdout 96–107)

| task | plain F16_mean | CQL F16_mean | CQL−plain [95% CI] | wins | p (Holm) | CQL vs B [95% CI] |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| Hopper | 2118.0 | 2852.5 | **+734.5 [385.7,1147.9]** | 12/12 | 0.0009 | +15.0 [−104.1,140.6] ns |
| Walker | 4882.6 | 5740.0 | **+857.4 [426.1,1324.9]** | 11/12 | 0.0009 | **−299.6 [−576.6,−107.3]**, still below B |
| HalfCheetah | 5054.6 | 5054.0 | −0.6 [−32.5,27.5] ns | 6/12 | 1.0 | +11.5 [−23.0,39.1] ns |

Calibrated CQL robustly closes most of the Hopper/Walker short-window collapse
relative to plain FQE (12/12 and 11/12 seeds), but it does **not** fully reach
B on Walker short-window (−299.6 [−576.6,−107.3]); Hopper CQL is statistically
indistinguishable from B (+15.0 ns).  HalfCheetah is neutral.

## 3. Dense1 Holdout — calibrated CQL + selected structural arms

CQL `margin 0.01` dense1, Δ vs B [95% CI], p (Holm), worst seed:

| task | CQL F_H0 | CQL L_H0_lcb2 | CQL F_H0_s5 |
| :--- | ---: | ---: | ---: |
| Hopper | **−1411.7 [−1788.1,−1016.6]**, 0/12 | **+530.2 [219.7,875.8]**, 8/12, worst −81.4 | **+494.6 [207.0,815.0]**, 9/12, worst −95.4 |
| Walker | **−4923.7 [−5326.2,−4518.3]**, 0/12 | **−143.4 [−247.3,−51.3]**, 2/12, worst −400.5 | **+5.5 [−46.3,58.7]**, 5/12, worst −72.4 |
| HalfCheetah | **+1149.7 [1114.0,1183.0]**, 12/12 | **+545.1 [522.7,568.6]**, 12/12 | **+373.3 [337.6,403.0]**, 12/12 |

Plain vs CQL (same arm, CQL−plain):

| task | F_H0 | L_H0_lcb2 | F_H0_s5 |
| :--- | ---: | ---: | ---: |
| Hopper | +1133.0 [996.3,1272.6] | +1263.5 [1043.9,1477.1] | +2015.0 [1884.0,2129.5] |
| Walker | +731.8 [375.9,1096.1] | +70.7 [−38.3,181.4] ns | +192.6 [114.5,295.6] |
| HalfCheetah | +121.2 [76.8,174.4] | −32.4 [−47.4,−17.6] | +11.1 [−37.6,65.9] ns |

Complementarity: `arm − CQL F_H0` (same CQL critic):

| task | L_H0_lcb2 − CQL F_H0 | F_H0_s5 − CQL F_H0 |
| :--- | ---: | ---: |
| Hopper | **+1941.9 [1800.0,2084.4]** | **+1906.3 [1755.2,2052.7]** |
| Walker | **+4780.3 [4412.1,5142.6]** | **+4929.2 [4549.8,5303.8]** |
| HalfCheetah | **−604.6 [−636.9,−571.6]** | **−776.4 [−816.3,−740.9]** |

### Safety and positive-claim evaluation (criteria locked before read)

- `CQL + F_H0` **fails safety** on both termination tasks (Hopper −1411.7,
  Walker −4923.7; 0/12 winning seeds).  Calibrated CQL alone is not a dense1
  solution, reproducing the pre-registered expectation.
- `CQL + F_H0_s5` **passes the pre-registered safety criterion** on Hopper
  (mean +494.6, worst seed −95.4) and Walker (mean +5.5, worst seed −72.4;
  no seed mean Δ <−500), and on HalfCheetah it is **Holm-significant positive
  vs B** (+373.3 [337.6,403.0], 12/12).  This is the single selected arm that
  satisfies both the termination-safety and non-termination-positive criteria
  on the untouched Holdout.
- `CQL + L_H0_lcb2` is positive on Hopper (+530.2, worst −81.4) and HC
  (+545.1, 12/12), but **fails the pre-registered safety criterion on Walker**
  (mean −143.4 [−247.3,−51.3], 2/12 wins, 7 seeds mean <−100).  Its dev
  Walker result was −44.1; the Holdout does not replicate safety.  This is a
  genuine selection/generalization failure and is reported as such.
- The dev-vs-Holdout contrast is informative: dev had four safe-eligible arms
  (`L_H0_lcb2`, `F_H0_s5`, `TR16`, `RATSB2`); the two selected did not both
  survive Holdout.  `F_H0_s5` (cooling/spacing) validates; `L_H0_lcb2`
  (locality+LCB) does not on Walker.  TR16/RATSB2 were not in the locked
  Holdout family and are not claimed.
- On HalfCheetah both structural arms sacrifice part of CQL+F_H0's
  +1149.7 gain (F_H0_s5 +373.3; L_H0_lcb2 +545.1), while remaining clearly
  positive vs B.  The short-window CQL benefit and HC dense1 gain therefore
  trade off against termination safety.

## 4. Holm family — 16/18 significant, with honest negatives

The locked 18-test family (`STAGE136_MUJOCO_CQL_HOLDOUT_FAMILY.json`, hash
`0dbe5a…`) contains: short F16_mean CQL−plain (3), dense CQL−plain F_H0 (3),
dense arm−CQL_F_H0 for L_H0_lcb2/F_H0_s5 (6), dense CQL+arm vs B (6).
**16/18 are Holm-significant at α=.05.**  Non-significant:
Walker `CQL F_H0_s5 − B` (+5.5 ns), HalfCheetah short
`CQL−plain F16_mean` (−0.6 ns).  Significant negative results (not hidden):
Walker `CQL L_H0_lcb2 − B` (−143.4), HalfCheetah `arm−CQL F_H0` for both
structural arms (−604.6, −776.4).  Full output:
`docs/results/stage136_cql_holdout/holm_family.csv`.

![Phase 2 Holdout results](docs/results/stage136_cql_holdout/holdout_cql_results.png)

## 5. Interpretation

1. **CQL calibration is real and robust for short-window safety**: it removes
   most Hopper/Walker F16 collapse over plain FQE on 12/12 and 11/12 Holdout
   seeds, is neutral on HC, and does not reach B on Walker.
2. **CQL alone does not fix full-horizon dense1**: CQL+F_H0 still collapses on
   Hopper/Walker.  This rules out the simplest "better critic alone" story.
3. **CQL + a light cooling interval (`F_H0_s5`) is the first combination that
   is both safe on Hopper/Walker and positive on HalfCheetah on untouched
   Holdout.**  Local+LCB (`L_H0_lcb2`) was safe on dev but fails Walker on
   Holdout; the boundary is not "any structural control" but depends on which
   control and task.
4. **The critic and the structure are complementary, not interchangeable**:
   on Hopper, CQL turns plain structure from collapse to positive; on
   HalfCheetah, structure costs part of CQL's positive dense1 gain.  The
   unified "no-switch" claim is nuanced: the structural control is not free,
   and its benefit is concentrated in termination safety.
5. **MuJoCo is now frozen** for Stage 13.6; no further Holdout tuning.

## 6. Artifacts

```text
STAGE136_PHASE2_RESULTS.md
STAGE136_MUJOCO_CQL_HOLDOUT_PROTOCOL.md / FAMILY.json
docs/results/stage136_cql_holdout/holm_family.csv
docs/results/stage136_cql_holdout/holdout_fqe_calibration.csv
docs/results/stage136_cql_holdout_short/cql_holdout_short.csv
docs/results/stage136_cql_holdout_dense1/cql_holdout_dense1.csv
docs/results/stage136_cql_holdout/holdout_cql_results.png
runs/stage136_cql_holdout_short/... runs/stage136_cql_holdout_dense1/...
runs/stage136_cql_holdout/{family_inputs,summary}/...
checkpoints/stage136_cql/margin_a0.01/...
```
