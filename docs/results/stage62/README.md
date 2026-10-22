# Stage 6.2 result snapshot

Source: `runs/stage62/analysis/aggregate.csv` and `per_seed.csv` (3 training seeds 43/44/45,
48 validation states per seed, 96 gradient probes and 96 candidate sets per seed).

This is a **diagnostic-only** snapshot. It does not train a policy and does not claim a
return improvement.

Key aggregate values:

| metric | mean across seeds |
|---|---:|
| model-gradient sign error rate | 0.1778 |
| low-one-step-MSE quartile sign error rate | 0.1258 |
| predicted gain vs. true H-step gain correlation (s43, 96 probes) | 0.996 |
| mean predicted H-step gain | +0.0440 |
| mean true H-step gain | +0.0455 |
| false positives among predicted-positive steps | 0 |
| mean true long-horizon gain | +0.0080 |
| unrestricted oracle regret (H=2) | ~0.00037 |
| unrestricted false-choice rate | 0 |

Interpretation: in this diagnostic setting, the model's local action gradient is reliable
for the H=2 surrogate; the sign errors are concentrated in near-zero gradients. The
experiment therefore does **not** support building a gradient-calibration algorithm as the
next main contribution. See `README_STAGE6_2.md` for the full protocol and caveats
(validation states rather than failure rollouts, finite-difference step 0.08 vs diagnostic
step 0.15, shared SAC critic in `true_h`).
