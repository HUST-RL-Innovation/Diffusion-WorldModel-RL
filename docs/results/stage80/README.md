# Stage8.0 joint RSSM + diffusion

End-to-end joint fine-tuning of Stage6.5 RSSM and latent diffusion BC (1000 steps, gradient through posterior).

| task | joint | latent BC |
|---|---:|---:|
| nominal | -241.3 | -143.5 |
| mass | -404.5 | -246.8 |
| length | -306.2 | -133.8 |
| gravity | -656.8 | -312.8 |
| noise | -245.6 | -144.0 |
| delay | -250.1 | -145.6 |

Negative: naive joint loss destabilizes control; latent BC/latent planning remain better.
