# Stage8.9 Q-gap adaptive K

Signal: absolute Q1-Q2 gap at the current state; high gap -> K=4, else K=32; alpha=0.5.

## dev (20 episodes x 3 seeds, nominal)

| Q-gap threshold | mean | mean K |
|---:|---:|---:|
| 0.05 | -344.9 | 10.1 |
| 0.1 | -274.3 | 15.8 |
| **0.2** | **-235.1** | 20.0 |
| 0.5 | -290.6 | 24.9 |

## final (50 episodes x 3 seeds, threshold 0.2)

| gravity | mean | mean K | tail<-500 |
|---|---:|---:|---:|
| 10 | -393.4 | 17.2 | 14.3 |
| 12 | -429.4 | 16.4 | 14.3 |

Similar to ensemble-disagreement adaptive K (-393.4/-419.9 at mean K~20), but uses fewer calls. Still not better than fixed K=4 on nominal.
