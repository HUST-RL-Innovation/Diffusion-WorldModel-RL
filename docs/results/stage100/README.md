# Stage10.0 Mixed SAC + diffusion proposal

## Setup

- LunarLanderContinuous-v3
- base: 4 SAC candidates + trust 0.25 around candidate 0
- add M diffusion candidates with a separate trust_diff around candidate 0
- all candidates scored by the same frozen world model + terminal Q
- 3 seeds x 50 episodes

## Results

| method | diff M | trust_diff | mean | median | success |
|---|---:|---:|---:|---:|---:|
| SAC-only (Stage9.6) | 0 | - | **228.1** | 247.5 | **91%** |
| mixed | 4 | 0.5 | 223.9 | 242.7 | 83% |
| mixed | 8 | 0.5 | 226.1 | 249.3 | 83% |
| mixed | 4 | 1.0 | 195.4 | 242.7 | 73% |

## Finding

Adding a small diffusion candidate set does not improve the strong SAC planner:
- trust_diff 0.5: essentially neutral/slightly worse (223.9/226.1 vs 228.1);
- trust_diff 1.0: clearly worse (195.4), because more out-of-distribution diffusion
  actions are admitted.

Diffusion candidates do not add usable diversity around the SAC action; the
strong planner is already better without them.

Next: do not add diffusion as a candidate source in the strong planner; if a
method is needed, focus on state-conditional safety or a learned long-horizon
scorer.
