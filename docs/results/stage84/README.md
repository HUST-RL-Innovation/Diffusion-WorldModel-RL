# Stage8.4 Lunar candidate audit (INVALID — superseded by Stage10.3)

> **WARNING:** this script wrote normalized observations into `env.unwrapped.state`,
> which is not the Box2D physical state. The oracle/pred-oracle numbers below are
> invalid. Use `docs/results/stage103/README.md` for the corrected reset-seed
> action-prefix replay audit.

3 seeds x 36 states/group, K=32 diffusion candidates.

| group | pred 80-step | true2+Q | oracle | random |
|---|---:|---:|---:|---:|
| validation | +0.755 | +0.599 | +7.212 | -1.233 |
| SAC visited | +0.060 | 0.000 | +4.481 | +0.315 |
| planner visited | +0.018 | 0.000 | +4.939 | +0.385 |

Candidate pool contains large oracle gains, but predicted/trueQ selection is near chance.
