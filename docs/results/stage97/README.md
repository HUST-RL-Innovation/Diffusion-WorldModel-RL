# Stage9.7 Pendulum 2x2: proposal source x trust region

## Setup

- Pendulum-v1, g=10 and g=12
- Stage5 world model/teacher/diffusion per seed
- proposal source: diffusion or SAC + noise
- trust region: none or 1.0
- candidates: K=4/32
- alpha=0.5, horizon=2
- 3 seeds x 50 episodes

## Results (mean return)

| source | trust | K=4 g10 | K=32 g10 | K=4 g12 | K=32 g12 |
|---|---|---:|---:|---:|---:|
| diffusion | none | -325.0 | -654.8 | -464.7 | -828.0 |
| diffusion | 1.0 | -263.3 | -274.8 | -419.7 | -339.7 |
| SAC | none | -171.3 | -184.5 | -215.5 | -241.7 |
| SAC | 1.0 | -167.5 | -170.6 | -192.6 | -228.0 |

## Finding

- SAC proposals are dramatically stronger than diffusion proposals.
- With SAC proposals, the K=4->32 degradation largely disappears (only a small
  gravity drop remains).
- Trust region removes most of the severe diffusion K=32 degradation
  (-654.8 -> -274.8 nominal, -828.0 -> -339.7 gravity), though diffusion remains
  worse than SAC.
- Candidate-scaling harm is therefore conditional on weak proposals and/or
  absence of trust region, not a universal property.
