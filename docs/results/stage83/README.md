# Stage8.3 closed-loop candidate-count scan

Pendulum, diffusion planner, no trust region, 3 seeds x 50 episodes per cell.

| gravity | K | mean | median | tail< -500 |
|---|---:|---:|---:|---:|
| 10 | 4 | -407.8 | -232.7 | 14.7 |
| 10 | 8 | -584.4 | -274.7 | 21.3 |
| 10 | 16 | -702.9 | -521.0 | 24.3 |
| 10 | 32 | -723.6 | -397.1 | 23.3 |
| 12 | 4 | -438.3 | -355.6 | 17.0 |
| 12 | 8 | -590.8 | -574.5 | 26.3 |
| 12 | 16 | -761.4 | -953.0 | 36.3 |
| 12 | 32 | -868.9 | -1061.7 | 38.3 |

Closed-loop candidate scaling degrades both nominal and gravity 12; the single-step gravity gain in the audit does not survive closed-loop replanning.
