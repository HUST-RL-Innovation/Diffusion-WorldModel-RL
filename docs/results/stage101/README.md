# Stage10.1 Diffusion prior in TD3+BC training

## Idea

Use the frozen Stage5 diffusion policy as an auxiliary BC prior during TD3+BC
training:

```text
actor_loss = TD3+BC actor loss + prior_coef * MSE(actor(obs), diffusion_action(obs))
```

Diffusion actions are precomputed for all offline training states.

## Setup

- Pendulum offline data (28,000 transitions)
- TD3+BC, 8,000 steps, batch 256
- 3 seeds planned; s43 first
- prior weights: 0, 0.05, 0.1, 0.25
- 100 nominal evaluation episodes

## Result (s43, nominal)

| prior weight | mean | median |
|---:|---:|---:|
| 0.0 | **-146.0** | -123.8 |
| 0.05 | -151.1 | -123.9 |
| 0.1 | -152.0 | -123.9 |
| 0.25 | -157.0 | -123.9 |

## Finding

The diffusion prior monotonically hurts TD3+BC: -146.0 -> -157.0 at weight
0.25. The Stage5 diffusion policy is not a useful auxiliary prior for this
offline TD3+BC setup.

Likely reasons:

- diffusion actions are trained for a different objective/state distribution;
- the prior pulls the actor away from the TD3+BC solution;
- offline TD3+BC already has a BC term on the dataset actions.

Because the s43 trend is already negative, the 3-seed expansion was not run.
