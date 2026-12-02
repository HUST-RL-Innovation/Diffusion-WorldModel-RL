# Stage10.4/10.5 Walker2d (Minari) pipeline and corrected audit

## Public task

- Minari dataset: `mujoco/walker2d/medium-v0`
- 1044 episodes, ~1M transitions, observation 17, action 6
- converted into project `.npz` transitions
- 90/10 episode split

## Trained pieces (seed 43/44/45)

- TD3+BC teacher on Walker2d: 10k steps, hidden 256
- Diffusion BC policy: 10k steps, 16 diffusion steps, obs-conditioned
- Stage5 residual world ensemble: 5 members, 6k steps

No environment was used during training; data came from Minari.

## Corrected audit protocol

- collect states from TD3BC and diffusion-planner trajectories
- every branch starts from `reset(seed)` and replays the exact action prefix
- verify replay observations
- generate 32 diffusion candidates, model scores all, K=4 is the prefix
- true2+Q and 80-step returns use the TD3BC actor as continuation policy
- strong baseline = TD3BC action itself branch return

## Results (3 seeds x 18 states/group)

| group | pred4 vs baseline | pred32 vs baseline | true2+Q vs baseline | oracle vs baseline |
|---|---:|---:|---:|---:|
| TD3BC visited | -2.870 | -7.083 | -5.830 | **+28.958** |
| planner visited | -2.615 | -7.169 | -9.063 | **+22.486** |

Relative to the diffusion reference:

| group | pred4 gain | pred32 gain | true2+Q gain | oracle gain |
|---|---:|---:|---:|---:|
| TD3BC visited | 2.088 | -2.125 | -0.872 | 33.916 |
| planner visited | 3.339 | -1.215 | -3.109 | 28.440 |

## Findings

- On a public 17-D observation / 6-D action task, the candidate pool contains
  **+22~+29 return** over the TD3BC baseline.
- Both K=4 and K=32 model selection are **worse than TD3BC** on average.
- Increasing K from 4 to 32 makes selection worse (-2.6/-2.9 -> -7.1).
- true2+Q does not fix it.
- pred-oracle agreement is 1.9-5.6%, close to chance.
- This is the strongest cross-task evidence so far: the bottleneck is scoring,
  not candidate availability, and the oracle is far above a strong offline
  baseline.
