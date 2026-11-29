# Stage7.2 latent diffusion

RSSM `h+z` -> 16-step diffusion BC -> online posterior eval.

| task | raw latent | normalized latent |
|---|---:|---:|
| nominal | -596.0 | -221.6 |
| mass 1.5 | -814.2 | -387.8 |
| length 0.8 | -747.1 | -245.1 |
| gravity 12 | -958.9 | -581.0 |
| noise 0.05 | -612.3 | -221.8 |
| delay 1 | -634.6 | -231.1 |

Negative result: latent conditioning alone does not make diffusion competitive; per-dim latent normalization helps a lot but still trails latent BC (-143.5) and needs value/planning selection.
