# Stage9.6 Lunar trust-region SAC planner: candidate-count scan

## Setup

- LunarLanderContinuous-v3
- frozen Stage7.5 world model per seed
- frozen SAC teacher
- candidates: deterministic SAC action + noisy SAC actions
- trust region 0.25 around candidate 0
- horizon 4
- 3 seeds x 50 episodes

## Results

| K | mean | median | success | tail<-500 |
|---:|---:|---:|---:|---:|
| 4 | 228.1 | 247.5 | 91% | 0.3 |
| 8 | 232.6 | 249.6 | 92% | 0.0 |
| 16 | 234.2 | 248.5 | 93% | 0.0 |
| 32 | 234.3 | 248.2 | 89% | 0.0 |

## Interpretation

With a strong trust-region SAC planner, candidate count does **not** degrade
Lunar performance; means are flat/slightly increasing (228.1 -> 234.3).

This is a negative cross-task result for the "more candidates always hurt"
claim. The Pendulum degradation is therefore conditional on proposal quality
and/or the absence of a trust region, not a universal property of candidate
scaling.
