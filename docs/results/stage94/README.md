# Stage9.4 local refinement of K=4 candidates

Generate K=4 diffusion candidates, score them, take the best, then sample M
Gaussian perturbations around it and re-score. No extra diffusion calls.

## dev (20 episodes x 3 seeds, nominal)

| M | sigma | mean |
|---:|---:|---:|
| 4 | 0.1 | -299.9 |
| 8 | 0.1 | -304.3 |
| 8 | 0.25 | -308.5 |
| 4 | 0.25 | -357.5 |
| K=4 baseline (alpha .5) | - | **-253.5** |

Local action perturbation does not improve on the K=4 candidate; it adds
scoring noise and is rejected before final evaluation.
