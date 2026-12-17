# Stage 12.0 R05–R08 — new-seed independent replication

Main report: [STAGE120_R05_R08_RESULTS.md](../../../STAGE120_R05_R08_RESULTS.md)  
Correction artifacts: [stage120_correction](../stage120_correction/README.md)

R05: 48 models (seeds 60–83), 192 files, 32 smoke episodes. R06: 768 shards,
36,864 calibration episodes. R07: 384 shards, 24,576 deployment episodes.
R08: 20,000-bootstrap primary/secondary/delete-one/per-model analysis.

Corrected primary C1: Hopper LF32−ShuffleLF32 +203.69 [122.85, 267.05];
Walker +56.43 [13.64, 106.69] — replicated. C2 low-budget deployment not fully
supported: no clear net gain, and M8 does not reliably beat fixed F/Pool8/LF12.

Archives and data are under `docs/results/stage120_r05`, `stage120_r06`,
`stage120_r07`, `stage120_r08`; raw run directories on hep0 are
`runs/stage120_r05_20261216` through `runs/stage120_r08_20261216`.
