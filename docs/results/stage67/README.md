# Stage6.7 second task + latent policy

## Latent BC (RSSM h+z)

| task | latent BC | SAC | MLP BC |
|---|---:|---:|---:|
| pendulum | -143.5 | -144.3 | -148.4 |
| pendulum_mass15 | -236.9 | -191.2 | -217.3 |
| pendulum_length08 | -131.9 | -126.7 | -128.7 |
| pendulum_gravity12 | -370.9 | -181.6 | -790.9 |
| pendulum_noise005 | -144.2 | -145.1 | -149.1 |
| pendulum_delay1 | -145.4 | -149.9 | -152.9 |

## MountainCar expert BC

| policy | mean | median | tail<-500 |
|---|---:|---:|---:|
| diffusion_bc | -41.1 | -80.0 | 0.0 |
| diffusion_bc_ddim | -9.9 | -9.9 | 0.0 |
| diffusion_bc_mean | -14.3 | -14.3 | 0.0 |
| heuristic | 88.9 | 89.1 | 0.0 |
| mlp_bc | 89.4 | 89.6 | 0.0 |
| random | -33.2 | -33.2 | 0.0 |
| zero | 0.0 | 0.0 | 0.0 |
