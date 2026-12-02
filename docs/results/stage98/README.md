# Stage9.8 Lunar proposal x trust-region 2x2

## Setup

- LunarLanderContinuous-v3
- proposal: diffusion or SAC + noise
- trust region: none (trust=100) or 0.25
- K=4/32
- 3 seeds x 50 episodes

Existing cells reused from Stage8.5 (diffusion+trust) and Stage9.5/9.6 (SAC);
the new cells are diffusion without trust. `trust=none` is implemented as
`--trust 100` because `stage75_eval_lunar_planner.py` parses `--trust` as float;
the corrected launcher archives this explicitly.

The diffusion+trust 0.25 cells in this table are reused from Stage8.5 and were
not rerun with a shared anchor in this stage; treat the source/trust interaction
as exploratory until the unified Protocol v2 Lunar rerun.

## Results

| source | trust | K=4 mean | K=4 success | K=32 mean | K=32 success |
|---|---|---:|---:|---:|---:|
| diffusion | none | -164.8 | 1% | -225.2 | 1% |
| diffusion | 0.25 | -162.2 | 0% | -164.9 | 0% |
| SAC | none | 188.7 | 65% | 180.1 | 69% |
| SAC | 0.25 | 228.1 | 91% | 234.3 | 89% |

## Finding

- On Lunar, diffusion proposals are too weak to reach 200 regardless of K/trust.
- Still, the same interaction appears as on Pendulum: without trust, diffusion
  K=32 degrades (-164.8 -> -225.2); with trust 0.25 the degradation disappears
  (-162.2 -> -164.9).
- With SAC proposals, K=32 does not degrade and trust improves the overall level
  (188.7/180.1 -> 228.1/234.3).
- This supports the conditional mechanism across two tasks: candidate scaling
  is harmful mainly for weak proposals without trust; strong proposals and/or
  trust remove the harm.
