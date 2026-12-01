# Stage9.9 paired bootstrap statistics

Paired bootstraps (10,000 resamples) for K=32 vs K=4 differences.

- Stage9.7/9.8/8.3: paired on `(seed, reset_seed)`, episode-level.
- Stage8.2: only seed-level values are available in the aggregate audit CSV
  (`n=3` seeds); this is underpowered and is not a state-level CI.

## Key intervals

| stage | condition | mean diff (K32-K4) | 95% CI |
|---|---|---:|---:|
| 9.7 | diffusion, trust 1.0, g10 | -11.6 | [-49.2, 25.9] |
| 9.7 | diffusion, trust 1.0, g12 | +80.0 | [46.6, 114.4] |
| 9.7 | diffusion, no trust, g10 | -329.7 | [-404.2, -255.7] |
| 9.7 | diffusion, no trust, g12 | -363.3 | [-445.8, -277.2] |
| 9.7 | SAC, trust 1.0, g10 | -3.2 | [-6.6, -0.8] |
| 9.7 | SAC, trust 1.0, g12 | -35.4 | [-46.5, -24.7] |
| 9.7 | SAC, no trust, g10 | -13.3 | [-22.1, -5.6] |
| 9.7 | SAC, no trust, g12 | -26.2 | [-43.1, -11.4] |
| 9.8 | Lunar diffusion, no trust | -60.5 | [-80.1, -42.7] |
| 8.3 | Pendulum closed-loop, g10 | -315.8 | [-388.2, -244.1] |
| 8.3 | Pendulum closed-loop, g12 | -430.6 | [-504.5, -353.1] |
| 8.2 | validation | +0.006 | [-0.824, 0.836] |
| 8.2 | visited nominal | -1.129 | [-2.019, -0.325] |
| 8.2 | visited gravity | +0.705 | [-1.408, 2.817] |

## Reading

- The severe diffusion/no-trust degradation is statistically clear, not a seed
  fluctuation.
- Trust region removes the nominal diffusion degradation (CI crosses zero) and
  even makes K=32 better on gravity 12.
- SAC strong proposals keep the K=32 penalty small (nominal -3.2) but not zero;
  gravity still shows a significant -35.4.
- Lunar diffusion no-trust K=32 degradation is also clear.
- Stage8.2 visited nominal CI excludes zero, but only 3 seed-level values are
  available; treat it as directionally consistent, not a precise CI.
