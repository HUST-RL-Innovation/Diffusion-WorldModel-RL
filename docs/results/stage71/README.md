# Stage7.1 corrected experiments

## Corrections

1. Dreamer `reinforce` critic is now trained (value graph retained; actor baseline detached).
2. latent BC checkpoint selection uses `val`; `test` is independent.

## latent BC (val-selected)

| task | mean | sd |
|---|---:|---:|
| nominal | -143.5 | 1.1 |
| mass 1.5 | -246.8 | 11.4 |
| length 0.8 | -133.8 | 18.2 |
| gravity 12 | -312.8 | 152.1 |
| noise 0.05 | -144.0 | 1.2 |
| delay 1 | -145.6 | 1.2 |

## Dreamer corrected critic

| task | with BC prior | without BC prior |
|---|---:|---:|
| nominal | -156.0 ± 21.1 | -1297.5 ± 74.2 |
| mass 1.5 | -240.0 ± 22.8 | -1267.8 ± 55.8 |
| length 0.8 | -134.7 ± 20.5 | -1346.3 ± 152.4 |
| gravity 12 | -569.0 ± 297.8 | -1317.6 ± 105.6 |
| noise 0.05 | -155.5 ± 19.3 | -1297.6 ± 73.9 |
| delay 1 | -158.8 ± 21.6 | -1301.5 ± 71.3 |

## Interpretation

- Correcting the critic makes the old -144.2 Dreamer claim invalid; the corrected BC-prior model is -156.0, below latent BC -143.5.
- Without the BC prior, Dreamer collapses to about -1300.
- The current Dreamer numbers are therefore dominated by the behavior prior, not by effective latent imagination.
