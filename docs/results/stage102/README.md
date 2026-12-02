# Stage10.2 Protocol v2: nested candidate pools

## Motivation

The earlier Stage9.7/9.8 K=4 cells were generated independently, not as the first
four items of the same K=32 pool. This stage fixes that: every K is a prefix of
one 32-candidate pool, with one anchor and one scoring rule.

## Cells

- source: diffusion / SAC
- trust: none / 1.0
- K: 4 / 32 (nested prefixes)
- gravity: 10 / 12
- 3 seeds x 50 episodes

## Primary results

| source | trust | gravity | K4 | K32 |
|---|---|---:|---:|---:|
| diffusion | none | 10 | -375.3 | -654.8 |
| diffusion | 1.0 | 10 | -254.4 | -274.8 |
| SAC | none | 10 | -174.4 | -184.5 |
| SAC | 1.0 | 10 | -167.6 | -170.6 |
| diffusion | none | 12 | -408.4 | -828.0 |
| diffusion | 1.0 | 12 | -427.5 | -339.7 |
| SAC | none | 12 | -216.9 | -241.7 |
| SAC | 1.0 | 12 | -192.6 | -228.0 |

## Selection controls (diffusion)

| trust | gravity | K | model | random | subset_model |
|---|---|---:|---:|---:|---:|
| none | 10 | 4 | -375.3 | -304.3 | -371.3 |
| none | 10 | 32 | -654.8 | -288.6 | -639.1 |
| 1.0 | 10 | 4 | -254.4 | -309.1 | -238.1 |
| 1.0 | 10 | 32 | -274.8 | -301.5 | -259.0 |
| none | 12 | 4 | -408.4 | -556.2 | -404.4 |
| none | 12 | 32 | -828.0 | -597.1 | -824.6 |
| 1.0 | 12 | 4 | -427.5 | -603.6 | -435.6 |
| 1.0 | 12 | 32 | -339.7 | -577.5 | -341.1 |

## Paired bootstrap (K32-K4, episode-level, 10k resamples)

| source | trust | gravity | mean diff | 95% CI |
|---|---|---:|---:|---:|
| diffusion | none | 10 | -279.5 | [-350.4, -209.7] |
| diffusion | none | 12 | -419.6 | [-499.2, -335.0] |
| diffusion | 1.0 | 10 | -20.5 | [-49.9, 7.9] |
| diffusion | 1.0 | 12 | +87.9 | [50.0, 126.0] |
| SAC | none | 10 | -10.2 | [-20.2, -0.1] |
| SAC | none | 12 | -24.8 | [-40.9, -11.2] |
| SAC | 1.0 | 10 | -3.1 | [-6.4, -0.8] |
| SAC | 1.0 | 12 | -35.4 | [-46.5, -24.7] |

## Findings

- With nested pools, diffusion without trust still degrades strongly with K:
  - g10: -375.3 -> -654.8;
  - g12: -408.4 -> -828.0.
- Trust removes the severe degradation:
  - g10: -254.4 -> -274.8;
  - g12: -427.5 -> -339.7 (K32 better).
- SAC proposal is much stronger and nearly flat in K.
- Random selection avoids the catastrophic K32 result, but is generally much
  worse than model selection under trust / SAC. This is consistent with a
  scoring problem, not just candidate-order noise.
- `subset_model` (random 4 of 32 + model selection) still degrades badly without
  trust, so the K=4 protection is not merely "the first four happen to be good".
