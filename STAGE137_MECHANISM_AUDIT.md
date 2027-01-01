# Stage 13.7 | Mechanism audit of existing evaluations

Post-hoc, no refitting. Recreate with Python and NumPy from the repository root.

~~~sh
python scripts/stage130/stage137_mechanism_audit.py --runs /path/to/runs
~~~

Inputs are the 48 Hopper dense holdout shards and 64 AntMaze 3B dense
shards. [Input hashes](docs/results/stage137_audit/source_sha256.csv) identify
the exact data. B is matched by task, training seed and reset. Both copies
of B in the plain and margin conditions agree.

## Hopper

The full sample reproduces the +494.6 raw-return gain of margin .01 F_H0_s5.
Grouping uses each policy's mean B return. No full-sample seed lies in
[3000,3200). No seed was excluded.

| B return | Seeds | Episodes | B → margin s5 | Difference | Early termination | Mean length | Seed wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| <3000 | 7 | 448 | 2370.5 → 3229.7 | +859.1 | 70.09% → 24.11% | 620.9 → 882.1 | 7/7 |
| ≥3200 | 5 | 320 | 3491.2 → 3475.5 | −15.8 | 6.25% → 8.44% | 971.6 → 963.4 | 2/5 |
| All | 12 | 768 | 2837.5 → 3332.1 | +494.6 | 43.49% → 17.58% | 767.0 → 916.0 | 9/12 |

The two weighted contributions are +501.17 and −6.57. Reduced early
termination among lower-return policies accounts descriptively for the
gain. Grouping on B can mechanically correlate with change from B.
A [split-reset check](docs/results/stage137_audit/hopper_split_sensitivity.csv)
groups by odd resets and scores even ones, then reverses. The same seven
lower-return seeds gain +825.4 and +892.9. High-return seeds change by
−12.7 and −7.4, with s103 assigned to the middle bin in one split.
This check shares the same training seeds and is exploratory.
[Six arm summaries](docs/results/stage137_audit/hopper_stratum_rescue.csv)
and [all seed means](docs/results/stage137_audit/hopper_per_seed.csv) are available.

## AntMaze

Failure-only minimum Euclidean distance, median [Q1, Q3]. Onset quantiles
in the [full table](docs/results/stage137_audit/antmaze_distance_audit.csv)
use only episodes with an observed low or flipped posture. The table also
reports unconditional outcomes, P10/P90 and event denominators.

| Arm | U-Maze | Medium-Diverse | Medium ever flipped or low among failures |
|---|---:|---:|---:|
| B | 5.99 [5.33, 7.79] | 9.39 [4.50, 17.86] | 128/151 |
| F_H0 | 7.86 [7.48, 8.17] | 25.16 [22.85, 26.54] | 7/512 |
| CQL_F_H0 | 7.70 [7.41, 8.11] | 23.52 [19.67, 25.97] | 22/512 |
| IDQL_exp90 | 7.30 [6.22, 8.04] | 22.60 [20.44, 24.47] | 14/512 |
| L_H0 | 1.41 [0.69, 6.24] | 1.64 [1.21, 2.28] | 74/478 |

In Medium-Diverse, global selection commonly fails far from the goal.
Local selection often fails after a closer approach. Conditioning on a
post-intervention failure changes the populations. Euclidean proximity can
also cross a wall. This motivates unconditional motion checks, without
identifying a specific cause or wall contact.

## Reporting corrections inherited from Phase 2

The 24 newly trained locomotion margin ensembles and 12 reused Hopper
ensembles all used shared mean targets (independent_target=False).
The Phase 2 protocol specified independent targets for the new ensembles.
Preserve that discrepancy. The [snapshot](docs/results/stage137_audit/locomotion_fqe_snapshot.csv)
and the original sbatch command identify the implemented setting.
Seeds 96–107 appeared in earlier work. Two Hopper contrasts (+734.5,
+1133.0) were already available in Stage 13.5. Do not label all comparisons
as first-look estimates. The descriptive additive interaction between
conservative scoring and stride five depends on the task. Its sign is
positive on Hopper, negative on Walker2d and HalfCheetah.
See [factorial estimates](docs/results/stage137_audit/mujoco_interactions.csv).
Stage 13.4 CQL and the old unloaded IQL scoring arms remain withdrawn.
