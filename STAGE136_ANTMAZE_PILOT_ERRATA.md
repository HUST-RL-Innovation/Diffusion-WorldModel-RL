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

## Addendum 1 (20:30 CST): 15k calibration and selected α

The 15k retrains finished:

| model | umaze q / TD / gap | medium q / TD / gap | Gate 1 |
| :--- | :--- | :--- | :--- |
| plain 15k | −51.227 / 4.502 / −0.438 | −70.770 / 1.086 / −0.457 | PASS |
| CQL margin α=.005 (15k) | −50.172 / 4.564 / **+4.288** | −70.856 / 1.112 / **+9.357** | **PASS** |
| CQL margin α=.010 (15k) | −49.769 / 4.725 / +14.875 | −71.570 / 1.297 / +21.107 | PASS |

Both α=.005 and α=.010 pass the pre-specified CQL gate (`TD<5`,
`q_cql/q_plain ∈ [0.75,1.05]`, `ood_gap>0`).  By the selection rule in the
main erratum ("if more than one α passes, take the smallest α"), **α=.005 is
the selected pilot CQL critic** and is used for all dense1 AntMaze probes.
α=.05 was cancelled before running because α=.005 already passed both tasks.
The plain 15k and CQL α=.005 checkpoints are under
`checkpoints/stage136_antmaze/{plain,margin_a0.005}/`.

## Addendum 2 (20:30 CST): Stage 13.5 B numbers are not reproducible from the current checkpoint

While validating Gate 2, re-running the saved IQL actor on the same 64 resets
and same `antmaze_d4rl_env.py` gave different trajectories from the Stage 13.5
JSON:

| task | Stage 13.5 saved JSON | current checkpoint (deterministic, 1 thread) |
| :--- | ---: | ---: |
| umaze | 55/64 = 85.9% [75.4, 92.4] | **58/64 = 90.6% [81.0, 95.6]** |
| medium-diverse | 46/64 = 71.9% [59.8, 81.4] | **47/64 = 73.4% [61.5, 82.7]** |

Both old and new values pass the pre-registered thresholds (≥75% / ≥55%), so
the Stage 13.5 PASS conclusion stands.  However, the exact old numbers cannot
be reproduced from `iql_antmaze_umaze_s134.pt` as it exists now.  Metadata:
the checkpoint was born 02:23:13, **rewritten at 02:25:01**, and the old
`eval_umaze.json` was written at 02:25:44; the current checkpoint hash is
`f3dea518fa7181fe73bc5f70962de12b0833d144baa5f33df48477f83883494a`.
No log of the 02:25 rewrite was found, so its cause is unresolved and is
recorded rather than hidden.  Stage 13.6 uses the **current deterministic
checkpoint** for all AntMaze baselines and search comparisons; the old
85.9%/71.9% values are not mixed with the new 90.6%/73.4% values.  Gate 2 is
evaluated against the current B (90.6%) and R16 (79.7%); it passes.

## Addendum 3 (20:30 CST): probe horizon handling

`D4RLAntMazeEnv` has no Gymnasium TimeLimit wrapper, so reaching 700/1000
steps does not set `truncated`.  The first probe launch failed an assertion
and wrote no result; the probe now explicitly marks horizon-reaching episodes
as truncated.  No result was read before this fix.
