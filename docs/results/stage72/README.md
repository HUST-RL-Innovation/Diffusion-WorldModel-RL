# Stage7.2 latent diffusion

RSSM `h+z` -> 16-step diffusion BC -> online posterior eval.

| task | latent diffusion |
|---|---:|
| nominal | -596.0 |
| mass 1.5 | -814.2 |
| length 0.8 | -747.1 |
| gravity 12 | -958.9 |
| noise 0.05 | -612.3 |
| delay 1 | -634.6 |

Negative result: latent conditioning alone does not make diffusion competitive; candidates need value/planning selection.
