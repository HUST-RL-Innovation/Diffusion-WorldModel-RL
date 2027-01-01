# Stage 13.7 resource amendment | 2027-01-01 CST

Smoke 9414 passed on both tasks. Array 9416 encountered Slurm Prolog
failures on compute nodes and was cancelled to respect the requested low
concurrency. Keep its 33 complete shards. Resume only missing indices with
an array throttle of four single-thread CPU tasks, low scheduling priority
on hepnode0. No GPUs. Do not launch the optional TD3+BC training.
Only the Slurm resource directives and the corresponding launcher digest
change. Statistical design, evaluator, reference checks, seeds and arm set
are unchanged from 4586c2b. Partial files do not count as completed data.
Both completed subsets are validated against the same evaluator SHA-256.
