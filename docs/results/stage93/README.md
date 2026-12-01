# Stage9.3 candidate-margin adaptive K

Generate a 4-candidate pool and score it. If the top1-top2 margin is below
threshold (ambiguous), expand to K=32; otherwise use the K=4 pool.

## dev (20 episodes x 3 seeds, nominal)

| margin threshold | mean | mean K |
|---:|---:|---:|
| 0.005 | -288.0 | 10.8 |
| **0.01** | **-277.1** | 14.5 |
| 0.02 | -290.6 | 18.9 |
| 0.05 | -339.0 | 23.5 |

## final (50 episodes x 3 seeds, threshold 0.01)

| gravity | mean | median | mean K | tail<-500 |
|---|---:|---:|---:|---:|
| 10 | -394.9 | -233.0 | 13.4 | 14.0 |
| 12 | -478.2 | -401.2 | 12.2 | 19.3 |

Margin trigger is call-efficient but does not beat fixed K=4 on nominal or gravity; gravity is worse than Q-gap adaptive.
