# Stage 13.6 Phase 3A pilot erratum — AntMaze FQE step budget

2026-12-31 20:15 CST · branch `stage13.6-ccfa` · written before the
corrective 15k plain/CQL checkpoints were evaluated on any reset.  Applies only
to the s134 AntMaze pilot; no Phase 3B or Holdout result exists yet.

## What failed

`STAGE136_PROTOCOL.md` §3 scheduled plain and CQL FQE at 100k steps.  The plain
100k runs finished at 20:09:

| task | val_q_mean | val_td_rmse | val_q_rand_mean | ood_gap | Gate 1 (plain) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| umaze | −59.351 | **5.579** | −59.078 | −0.136 | **FAIL** (`val_td_rmse < 5.0` violated) |
| medium_diverse | −90.712 | 1.214 | −90.975 | −0.224 | PASS (q inside [−100,−50]) |

The umaze validation TD RMSE rose from 0.80 at step 1 to 4.97 at 20k, 5.41 at
30k, 5.68 at 40k, 5.58 at 100k while training TD RMSE stayed ≈2.0, i.e. the
100k 5-member FQE overfits the 900k-transition training split on the shorter
umaze task.  The two 100k CQL jobs were still pending when this failure was
found and were **cancelled before running**; no CQL 100k scalar is reported or
used.  The plain 100k checkpoints and CSVs are preserved under
`checkpoints/stage136_antmaze/plain_100k/` as the failed pilot evidence.

## Corrective single-seed calibration (allowed by the pilot "fix before 3B" rule)

Only the **validation split** (`val.npz`) and the frozen IQL training Q means
(umaze −50.722, medium-diverse −75.362) are used to select the step budget; no
evaluation reset is touched.

Rule, fixed before the 15k checkpoints were produced:

1. Scan the logged validation steps 10k–30k of the 100k plain run.
2. Require both tasks to satisfy the pre-registered plain calibration gate
   (`q_mean` inside the task band and `val_td_rmse < 5.0`).
3. Among common step budgets satisfying (2), choose the one minimising the mean
   absolute deviation of `val_q_mean` from the frozen IQL Q mean.

The logged candidates give:

| common step | umaze q (|q−IQL|, TD) | medium q (|q−IQL|, TD) | mean |q−IQL| | feasible? |
| ---: | :--- | :--- | ---: | :--- |
| 10k | −45.1 (5.6, 3.67) | −57.0 (18.4, 0.91) | 12.0 | yes |
| **15k** | **−51.2 (0.5, 4.50)** | **−70.8 (4.6, 1.09)** | **2.55** | **yes, selected** |
| 20k | −53.6 (2.9, 4.97) | −79.7 (4.3, 1.10) | 3.6 | yes |
| 25k | −55.4 (4.7, 5.28) | −84.8 (9.4, 1.18) | 7.05 | no (umaze TD) |
| 30k | −56.6 (5.9, 5.41) | −88.3 (12.9, 1.19) | 9.4 | no (umaze TD) |

**15k steps** is selected for both tasks.  Plain 15k is retrained; calibrated
CQL is trained for α∈{0.005, 0.01, 0.05} at 15k with the same data, actor,
reward shift −1.0, reward scale 0.1, bootstrap `1 − terminals`, and 5 critics.
The CQL α is chosen by the pre-registered Gate 1 rule: finite, `val_td_rmse <
5.0`, `q_cql/q_plain ∈ [0.75, 1.05]`, `ood_gap > 0`; if more than one α passes,
take the smallest α; if none passes, Gate 1 fails and Phase 3B does not start.

This is a documented deviation from the roadmap's "100k" step budget for the
AntMaze FQE pilot.  The failed 100k evidence remains in the report; the
corrective 15k schedule, if it passes, is what Phase 3B must pre-register.
