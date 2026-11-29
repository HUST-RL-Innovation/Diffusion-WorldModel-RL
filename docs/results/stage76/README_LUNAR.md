# Stage7.6 IQL — LunarLander extension

IQL with expectile V + AWR + BC stabilizer, 3 seeds x 50 episodes on LunarLander.

| policy | mean | success |
|---|---:|---:|
| SAC (deterministic, 50-ep) | 216.4 | 88% |
| MLP BC | 237.0 | 91% |
| TD3+BC | 248.7 | 95% |
| IQL | 231.2 | 90% |
| Diffusion BC | -43.1 | 0% |

IQL beats the deterministic SAC eval and is competitive with MLP BC, but TD3+BC remains stronger on LunarLander.
