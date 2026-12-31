# Stage 13.6 AntMaze Phase 3B protocol addendum — evaluation implementation lock

2026-12-31 20:38 CST · branch `stage13.6-ccfa` · written **before** any Phase
3B seed finished IQL training and before any 3B probe run.  The substantive
pre-registration (`STAGE136_ANTMAZE_PROTOCOL.md`, commit `1f9d81a`) is
unchanged; this addendum only locks the evaluation/analysis implementation
hashes that were written after the protocol commit.

- Locked core probe (already in the protocol): `antmaze_causal_probes.py`,
  SHA-256 `89567fdc4b00044cf1b4a85c6bff1aeef8d0ac5065fee4049d14442c344d0d23`.
- New 3B launcher reuses the core `run_episode` unchanged and maps
  `(seed, task, part)` to the new-seed model paths:
  - `stage136_antmaze_holdout_eval.py` — `55d7312deace2db9921c80cc586155633b6936ac6c7d5215310f4159a9f3c05d`
  - `stage136_antmaze_holdout_summary.py` — `28857d34b3b391876ba3bab0be5361852aa0ba1469650a8f1cbce435188d2f91`
  - `stage136_antmaze_holdout_probes.sbatch` — `5d849e56866006bb23a3085625b9cc41b0464f355183531fdc3fa095aa611396`
- Analysis: two-level paired bootstrap over 8 seeds ×64 resets (20,000; RNG
  13606), family pass with SHA check against
  `d802b5be677bdb0e44199423772e5b8a3cf0d782042ff89ce6e0bfa03ba4582b`,
  Holm α=.05 across the 18 tests.  `stall_all_rate` is the mean of the binary
  per-episode `stalled` indicator; `flip_frac` is mean episode flip fraction.
- 3B raw directory: `runs/stage136_antmaze/probes_3b/raw`;
  summary files: `holm_family.csv`, `arm_summary.csv`, `per_seed.csv`,
  `contrasts_descriptive.csv`.
- 3B IQL array (16 jobs, s135–s142) was submitted at 20:32 and was still
  pending at this lock; no 3B probe has been launched.
