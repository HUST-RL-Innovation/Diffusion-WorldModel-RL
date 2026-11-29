# Stage7.8 stronger latent diffusion fusion

Probe on s43 (nominal): qstrong -181.4, qonly -185.1, imagine -180.1 (Stage7.5 baseline -189.7).  
Full 3-seed run for `imagine`:

| task | mean |
|---|---:|
| nominal | -193.7 |
| mass | -300.7 |
| length | -169.8 |
| gravity | -408.1 |
| noise | -194.0 |
| delay | -198.5 |

The s43 gain does not reproduce at 3 seeds; weight tuning is not the bottleneck.
