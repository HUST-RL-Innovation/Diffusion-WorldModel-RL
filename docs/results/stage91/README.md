# Stage9.1 Q-ensemble lower confidence bound

Terminal score:

```text
tail_q = min(Q1,Q2) - beta * |Q1-Q2|
score = 2-step reward + gamma^2 * alpha * tail_q
```

K=32, alpha=0.5.

## dev (20 episodes x 3 seeds, nominal)

| beta | mean |
|---:|---:|
| 0.1 | -395.4 |
| 0.25 | -371.8 |
| 0.5 | -337.5 |
| **1.0** | **-300.3** |
| 1.5 | -333.6 |
| 2.0 | -331.3 |

## final (50 episodes x 3 seeds, beta=1.0)

| gravity | mean | median | tail<-500 |
|---|---:|---:|---:|
| 10 | -563.7 | -244.3 | 18.0 |
| 12 | -788.5 | -940.5 | 38.3 |

Q-LCB improves fixed K=32 (alpha=0.5: -654.8/-828.0) but remains worse than K=4 (-325.0/-464.7).
