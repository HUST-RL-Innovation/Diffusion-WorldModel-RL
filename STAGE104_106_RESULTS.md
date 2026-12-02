# Stage10.4–10.6: Walker2d public-task audit and predictor

## 1. Public task

Minari `mujoco/walker2d/medium-v0`:

- 1044 episodes / ~1M transitions
- obs 17, action 6
- TD3+BC teacher, diffusion BC, 5-member Stage5 world ensemble, seeds 43/44/45.

## 2. Corrected audit (reset-seed + action-prefix replay)

3 seeds × 18 states/group, K=4 prefix of a 32-candidate diffusion pool.

| group | pred4 vs TD3BC | pred32 vs TD3BC | true2+Q vs TD3BC | oracle vs TD3BC |
|---|---:|---:|---:|---:|
| TD3BC visited | -2.870 | -7.083 | -5.830 | **+28.958** |
| planner visited | -2.615 | -7.169 | -9.063 | **+22.486** |

Relative to the diffusion reference:

| group | pred4 gain | pred32 gain | true2+Q gain | oracle gain |
|---|---:|---:|---:|---:|
| TD3BC visited | 2.088 | -2.125 | -0.872 | 33.916 |
| planner visited | 3.339 | -1.215 | -3.109 | 28.440 |

Findings:

- **strong baseline gap**: the pool contains +22~+29 over TD3BC, but both K=4
  and K=32 model selections are worse than TD3BC on average;
- K=32 is worse than K=4;
- true2+Q does not fix selection;
- pred-oracle agreement is 1.9-5.6%, near chance.

This is now a public, high-dimensional task with a strong offline baseline, and
it supports the "scoring is the bottleneck" claim.

## 3. Predictive-rule attempt (negative)

Train a linear harm predictor on two Walker2d seeds, test on the third.

| test seed | AUC | policy vs baseline | always K4 | always K32 |
|---:|---:|---:|---:|---:|
| 43 | 0.458 | +18.322 | +17.812 | +13.504 |
| 44 | 0.451 | -10.179 | -9.951 | -14.458 |
| 45 | 0.506 | -16.744 | -16.089 | -20.424 |

The scalar features (score std, margin, uncertainty, Q gap, action std) do not
predict K32 harm. This negative result is important: the predictive-diagnostic
route is not established yet.

## 4. What this changes for CCF-B

Route A now has:

- a third **public task** (Minari Walker2d, 17-D obs / 6-D action);
- a **strong baseline oracle gap** (+22~+29 over TD3BC);
- corrected branch protocol with reset-seed replay;
- honest negative result for the simple predictor.

Still missing for a strong CCF-B method/diagnostic claim:

- a predictive signal that works on held-out tasks;
- a method that improves selection under equal budget;
- ideally more than one strong baseline family.

But the core mechanism evidence is now substantially stronger and crosses
Pendulum / Lunar / Walker2d.
