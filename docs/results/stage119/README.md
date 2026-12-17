# Stage 11.9 results — Hopper four-role separation

Main report: [STAGE119_RESULTS.md](../../../STAGE119_RESULTS.md)

This directory contains the frozen Stage 11.9 R00–R02 outputs:

- `role_effects.csv` — six effects for F−L, F−P4, P4−L, with bootstrap and
  Bonferroni intervals, leave-one-pair minimum and stability flag.
- `role_pair_effects.csv` — per-seed-pair I and raw mean differences.
- `role_leave_one_pair_out.csv` — leave-one-pair-out I.
- `role_effects.png` / `.pdf` — per-pair and pooled role-effect figure.
- `role_effects.json` — machine-readable values and counts.
- `role_checks.json` — formal row/count/schema validation.
- `r00.json` — input, model, data and environment checks.
- `invariants.json` — R01 self-check and old-replay report.
- `qa.jsonl.gz` — 192 R01 self-check episodes.
- `stage119_results.tar.gz` — archive of code, raw shards, checks and summary.

Raw run directory on hep0:
`~/workspace/Diffusion-WorldModel-RL/runs/stage119_roles_20261215_1`.

Archive SHA-256: `e752dec1969c5dace00f548b67ce2826dba90ab8e36e21605a8e36032e7f6d27`.

No Stage 12.0 seeds (60–83) were used; no new models were trained; no paper or
GitHub main-branch files were modified by this run.
