# Stage7 Dreamer + MountainCar closed loop

## DreamerV1-lite (RSSM + latent BC prior)

| task | Dreamer | SAC | MLP BC |
|---|---:|---:|---:|
| pendulum | -144.2 | -144.3 | -148.4 |
| pendulum_delay1 | -155.7 | -149.9 | -152.9 |
| pendulum_gravity12 | -551.3 | -181.6 | -790.9 |
| pendulum_length08 | -123.4 | -126.7 | -128.7 |
| pendulum_mass15 | -241.2 | -191.2 | -217.3 |
| pendulum_noise005 | -144.8 | -145.1 | -149.1 |

## MountainCar closed loop

| policy | mean | success |
|---|---:|---:|
| diffusion_bc | -43.7 | 0% |
| heuristic | 88.9 | 100% |
| mlp_bc | 89.4 | 100% |
| planner_diffusion | -9.8 | 0% |
| planner_sac | 90.6 | 99% |
| sac_offline | 90.8 | 100% |
