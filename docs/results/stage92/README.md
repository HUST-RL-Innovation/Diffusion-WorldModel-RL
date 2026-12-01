# Stage9.2 Q-gap adaptive K + Q-LCB

High Q-gap -> K=4; otherwise K=32 with Q-LCB beta=1.0; alpha=0.5.

final, 3 seeds x 50 episodes:

| gravity | mean | mean K | tail<-500 |
|---|---:|---:|---:|
| 10 | -420.5 | 17.8 | 15.3 |
| 12 | -425.3 | 17.4 | 15.3 |

Similar to plain Q-gap adaptive (~-393/-429); no improvement over K=4.
