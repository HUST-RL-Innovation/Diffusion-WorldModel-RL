# Stage7.6 IQL

IQL with expectile V + AWR actor + BC stabilizer; 3 seeds x 100 episodes.

| task | IQL | SAC |
|---|---:|---:|
| nominal | -144.5 | -143.3 |
| mass 1.5 | -189.8 | -191.2 |
| length 0.8 | -122.0 | -126.7 |
| gravity 12 | -167.0 | -181.6 |
| noise 0.05 | -145.3 | -145.1 |
| delay 1 | -147.8 | -149.9 |

IQL is close to SAC on nominal and better on mass/length/gravity; this is the strongest standard offline baseline in the project.
