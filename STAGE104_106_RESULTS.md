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
| TD3BC visited | -6.493 | -8.561 | -5.602 | **+28.297** |
| planner visited | -3.628 | -1.725 | -2.953 | **+22.483** |

| group | pred4 vs IQL | pred32 vs IQL | true2+Q vs IQL | oracle vs IQL |
|---|---:|---:|---:|---:|
| TD3BC visited | -18.511 | -20.578 | -17.620 | **+16.279** |
| planner visited | -13.287 | -11.385 | -12.612 | **+12.824** |

Findings:

- **strong baseline gap**: the pool contains +22~+29 over TD3BC and +13~+16
  over IQL, but both K=4 and K=32 model selections are worse than the baselines;
- K=32 is worse than K=4 in point estimate, but the K32-K4 difference is not
  statistically significant on Walker2d;
- true2+Q does not fix selection;
- pred-oracle agreement is near chance.

This is now a public, high-dimensional task with a strong offline baseline, and
it supports the "scoring is the bottleneck" claim.

## 3. Predictive-rule attempt (negative)

Train a linear harm predictor on two Walker2d seeds, test on the third.

| test seed | AUC | policy vs baseline | always K4 | always K32 |
|---:|---:|---:|---:|---:|
| 43 | 0.517 | +16.381 | +11.348 | +17.200 |
| 44 | 0.338 | -9.423 | -9.891 | -10.755 |
| 45 | 0.409 | -15.990 | -16.639 | -21.874 |

The scalar features (score std, margin, uncertainty, Q gap, action std) do not
predict K32 harm. This negative result is important: the predictive-diagnostic
route is not established yet.

## 4. What this changes for CCF-B

Route A now has:

- a third **public task** (Minari Walker2d, 17-D obs / 6-D action);
- a **strong baseline oracle gap** (+22~+29 over TD3BC, +13~+16 over IQL);
- corrected branch protocol with reset-seed replay;
- honest negative result for the simple predictor.

Still missing for a strong CCF-B method/diagnostic claim:

- a predictive signal that works on held-out tasks;
- a method that improves selection under equal budget;
- ideally more than one strong baseline family.

But the core mechanism evidence is now substantially stronger and crosses
Pendulum / Lunar / Walker2d.
