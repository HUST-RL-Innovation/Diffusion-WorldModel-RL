# Stage 12.0 R08 — primary and deployment analysis

Corrected crossed analysis (see `docs/results/stage120_correction/`): 20,000 paired
bootstrap over 24 models, 8 batches and 128 starts. Primary: Hopper
LF32−ShuffleLF32 +203.69 [122.85, 267.05]; Walker +56.43 [13.64, 106.69].
M8 low-budget deployment shows no clear net gain; Walker M8−ShuffleM8 +101.34
[18.63, 192.86] passes adjusted intervals after correction. The pre-correction
files are in `precorrection/` and in the archive; the paper uses corrected
tables.
