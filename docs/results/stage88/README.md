# Stage8.8 equal-budget comparison

Final seeds, 50 episodes x 3 seeds.

| method | g10 | g12 | mean K |
|---|---:|---:|---:|
| K4 alpha.5 | -325.0 | -464.7 | 4 |
| K8 alpha.5 | -531.6 | -591.9 | 8 |
| K16 alpha.5 | -587.2 | -722.8 | 16 |
| K20 alpha.5 | -602.3 | -762.5 | 20 |
| K32 alpha.5 | -654.8 | -828.0 | 32 |
| K32 alpha1.0 | -723.6 | -868.9 | 32 |
| adaptive K | -393.4 | -419.9 | ~20 |

Adaptive K dominates fixed K=20 at similar budget; K=4 remains best on nominal.
