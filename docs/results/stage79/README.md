# Stage7.9 latent-space planning

RSSM prior rollout + latent diffusion proposals + latent BC anchor.

- candidates: 1 latent-BC action + 3 normalized latent-diffusion samples
- horizon: 3
- trust region: 0.5 around latent-BC action
- 3 seeds x 100 episodes

| task | latent plan | latent BC | latent diffusion RL | latent diffusion BC |
|---|---:|---:|---:|---:|
| nominal | **-150.3** | **-143.5** | -189.7 | -221.6 |
| mass 1.5 | -246.2 | -246.8 | -299.9 | -387.8 |
| length 0.8 | -135.3 | -133.8 | -163.2 | -245.1 |
| gravity 12 | -376.1 | -312.8 | -434.4 | -581.0 |
| noise 0.05 | -149.4 | -144.0 | -190.8 | -221.8 |
| delay 1 | -155.0 | -145.6 | -196.4 | -231.1 |

Latent planning recovers most of latent BC and clearly beats latent diffusion BC/RL, but does not beat latent BC. The gravity seed variance is large (-226 to -596).
