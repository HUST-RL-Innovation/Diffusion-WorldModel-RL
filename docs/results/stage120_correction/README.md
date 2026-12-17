# Stage 12.0 corrected crossed analysis

Main review: [论文就绪判断.md](论文就绪判断.md)  
Paper notes: [manuscript_notes.md](manuscript_notes.md)

This directory holds the corrected R08/R05–R08 and X01/X02 reanalysis supplied
with the readiness review:

- `deployment.csv` — corrected LF32/Shuffle, fixed-T, cost, and M8 secondary estimates.
- `lf32_net_exploratory.csv` — LF32 calibration-cost analysis.
- `crossover.csv` — X01/X02 first/later decomposition after the LF32 weight correction.
- `dose.csv` — X02-B dose and spacing.
- `leave_one.csv` — leave-one-model results under the crossed evaluation.
- `range_and_cost.png/.pdf` — Figure 1 in the paper.
- `inputs.csv`, `archive_files.json` — input and archive audit records.

The corrected primary estimates are Hopper +203.69 [122.85, 267.05] and
Walker +56.43 [13.64, 106.69]. The original pre-correction analysis and draft
are preserved in the project archives and in
`ccfa-workfiles/stage120-paper/archive/`; the paper uses the corrected tables.
