# Stage 13.6 Phase 3B | AntMaze closure

Campaign completed 2027-01-01 07:52 CST. This report supersedes the in-progress
status in the 2026-12-31 handoff. The original [protocol](STAGE136_ANTMAZE_PROTOCOL.md)
and [implementation lock](STAGE136_ANTMAZE_PROTOCOL_ADDENDUM.md) remain unchanged.

## Coverage

All eight seeds s135–142, 64 common resets, both tasks. The pilot s134 was
excluded, including its checkpoint rewrite. No post-read seed expansion.
The primary early-start runs comprise 64 short and 64 dense shards.
The secondary medium mid-start exploration was not run in 3B. The environment
is the validated D4RL-v2-compatible MuJoCo adapter. B success was 440/512
and 361/512. R16 success was 428/512 and 340/512. All 16 paired FQE calibration
checks passed at 15k steps, margin .005, reward shift −1.0. The failed pilot
100k setup remains documented in the pilot erratum.

## Locked findings

[A complete 18-row family](docs/results/stage136_antmaze_3b/holm_family.csv),
[arm summary](docs/results/stage136_antmaze_3b/arm_summary.csv) and
[per-seed records](docs/results/stage136_antmaze_3b/per_seed.csv) accompany this
report. Seven Holm-adjusted tests passed, including adverse effects.

| Success difference, percentage points [marginal 95% CI] | U-Maze | Medium-Diverse |
|---|---:|---:|
| F16 − F1 | +2.54 [−4.30, 8.98] | 0.00 [−9.38, 9.57] |
| F_H0 − B | −85.94 [−91.41, −79.88] | −70.51 [−77.73, −63.09] |
| L_H0 − F_H0 | +52.15 [42.19, 62.11] | +6.64 [2.73, 11.33] |

F_H0, CQL_F_H0 and IDQL_exp90 each achieved zero successes on both tasks.
The success endpoint cannot rank those three variants. Local restriction
partially recovered success while remaining below B. No short-window contrast
passed the family threshold. No equivalence claim follows.

The flip/low-posture fraction for F_H0 fell by 18.72 percentage points in
Medium-Diverse. Its U-Maze change was inconclusive. The original stalled flag
requires failure. Among failed U-Maze episodes, it held for B 72/72 and
F_H0 512/512. Among failed Medium-Diverse episodes, it held for B 151/151 and
F_H0 511/512. Retain the registered endpoint but avoid interpreting it as
independent mechanistic evidence. The subsequent Stage 13.7 motion contrasts
are reported separately.

## Statistical and implementation notes

The code resamples a shared vector of reset indices across sampled policy
seeds, matching the crossed grid. The protocol wording also permits a
within-seed reading. In a sensitivity replay using separate reset draws
per sampled seed, all seven Holm decisions were unchanged. Success-rate
intervals pooled across episodes in arm_summary are descriptive. For
paired effects use the bootstrap family, with separate Holm correction
for each Stage 13.6 family. See [sensitivity](docs/results/stage137_audit/antmaze_family_sensitivity.csv).

Earlier metadata keyed the two FQE weights by basename, overwriting the
plain digest. The later [weight snapshot](docs/results/stage137_audit/antmaze_fqe_snapshot.csv)
records the available models. Historical plain hashes cannot be recovered
from that metadata alone. Stage 13.7 binds each relative path separately
and checks historical controls at the episode level.
