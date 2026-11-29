# Stage7.5 latent diffusion RL + LunarLander closed loop

## Latent diffusion RL (true fusion)

Condition = normalized RSSM `h+z`; objective = BC + Q + Imagine + Anchor.

| task | latent diffusion RL | latent diffusion BC (norm) | latent BC |
|---|---:|---:|---:|
| nominal | -189.7 | -221.6 | -143.5 |
| mass 1.5 | -299.9 | -387.8 | -246.8 |
| length 0.8 | -163.2 | -245.1 | -133.8 |
| gravity 12 | -434.4 | -581.0 | -312.8 |
| noise 0.05 | -190.8 | -221.8 | -144.0 |
| delay 1 | -196.4 | -231.1 | -145.6 |

Adding Q/Imagine/Anchor improves over pure latent BC diffusion, but still trails latent BC.

## LunarLander closed loop

SAC -> 5-member ensemble -> trust-region planner (K=8, H=4, delta=0.25), 50 episodes x 3 seeds.

| policy | mean | success |
|---|---:|---:|
| SAC | 216.4 | 88% |
| MLP BC | 237.0 | 91% |
| TD3+BC | 248.7 | 95% |
| WM + SAC planner | 226.4 | 90% |
| WM + Diffusion planner | -168.3 | 0% |
| safe_sac (threshold 1.0) | 226.4 | 90% |

Planner_sac is slightly above SAC but below MLP/TD3BC; Diffusion planner fails. The safe threshold did not trigger in this run, so safe_sac equals planner_sac.
