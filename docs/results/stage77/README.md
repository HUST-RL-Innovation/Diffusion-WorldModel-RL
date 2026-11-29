# Stage7.7 Lunar safe threshold

Dev calibration (145000-145049) + final eval (140000-140049, 3 seeds x 50).

| policy | mean | success |
|---|---:|---:|
| planner_sac | 226.4 | 90% |
| safe_sac, threshold 0.03 | 223.5 | 89% |
| safe_sac, threshold 0.05 | 219.6 | 89% |

No threshold improved the planner; fallback to SAC loses planner gains. Best choice on Lunar is no fallback.
