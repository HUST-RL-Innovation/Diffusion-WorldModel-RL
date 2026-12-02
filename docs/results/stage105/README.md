# Stage10.4/10.5 Walker2d (Minari) pipeline and corrected audit

## Public task

- Minari dataset: `mujoco/walker2d/medium-v0`
- 1044 episodes, ~1M transitions, observation 17, action 6
- converted into project `.npz` transitions
- 90/10 episode split

## Trained pieces (seeds 43/44/45)

- TD3+BC teacher on Walker2d: 10k steps
- Diffusion BC policy: 10k steps, 16 diffusion steps, obs-conditioned
- Stage5 residual world ensemble: 5 members, 6k steps
- IQL strong baseline: 12k steps

No environment was used during training; data came from Minari.

## Corrected audit protocol

- collect states from TD3BC and diffusion-planner trajectories
- every branch starts from `reset(seed)` and replays the exact action prefix
- verify replay observations
- generate 32 diffusion candidates, model scores all, K=4 is the prefix
- true2+Q and 80-step returns use the TD3BC actor as continuation policy
- strong baselines: TD3BC action and IQL policy branch returns

## Results (3 seeds x 18 states/group)

| group | pred4 vs TD3BC | pred32 vs TD3BC | true2+Q vs TD3BC | oracle vs TD3BC |
|---|---:|---:|---:|---:|
| TD3BC visited | -6.493 | -8.561 | -5.602 | **+28.297** |
| planner visited | -3.628 | -1.725 | -2.953 | **+22.483** |

| group | pred4 vs IQL | pred32 vs IQL | true2+Q vs IQL | oracle vs IQL |
|---|---:|---:|---:|---:|
| TD3BC visited | -18.511 | -20.578 | -17.620 | **+16.279** |
| planner visited | -13.287 | -11.385 | -12.612 | **+12.824** |

## Findings

- On a public 17-D observation / 6-D action task, the candidate pool contains
  large oracle gains over both TD3BC and IQL.
- Model selection is worse than both strong baselines on average.
- true2+Q does not fix it.
- pred-oracle agreement is near chance.
- This is the strongest cross-task evidence for "candidate availability is not
  the bottleneck; scoring is".
- K32-K4 is not statistically significant on Walker2d; this task is not a clean
  third replication of candidate-scaling degradation.
