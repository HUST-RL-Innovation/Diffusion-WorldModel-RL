# Stage7.4 LunarLanderContinuous-v3

2D continuous action task; 8D observation.

| policy | mean | success |
|---|---:|---:|
| SAC (deterministic eval) | 216.4 | 88% |
| MLP BC | 237.0 | 91% |
| Diffusion BC | -43.1 | 0% |
| TD3+BC | 248.7 | 95% |

Data from stochastic SAC (100 episodes, mean 233.08); TD3+BC/MLP BC can exceed the deterministic SAC eval under this protocol.
