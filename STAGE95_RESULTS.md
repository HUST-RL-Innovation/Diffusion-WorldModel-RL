# Stage9.5 Lunar proposal repair: SAC proposals + closed-loop K

## Motivation

Lunar diffusion closed-loop was 0% success, so the candidate-scaling mechanism
could not be tested there. This stage replaces the diffusion proposal with
frozen SAC actions plus Gaussian action noise and reruns the closed-loop K scan.

## Setup

- LunarLanderContinuous-v3
- frozen Stage7.5 world model per seed
- frozen SAC teacher; candidates = deterministic teacher action + noisy SAC actions
- horizon 4, no trust region
- 3 seeds x 50 episodes

## Results

| K | mean | median | success | tail<-500 |
|---:|---:|---:|---:|---:|
| 4 | 188.7 | 239.9 | 65% | 0.0 |
| 8 | 184.4 | 239.2 | 68% | 0.0 |
| 16 | 178.2 | 235.8 | 64% | 0.0 |
| 32 | 180.1 | 242.9 | 69% | 0.3 |

## Interpretation

- Proposal repair works: Lunar closed loop is no longer 0% success (65–69%).
- However, K=4 → K=32 does not show the Pendulum-style degradation; means are
  flat (188.7 → 180.1), success is flat.
- This means the Lunar world-model planner with SAC proposals is not a clean
  test of the candidate-scaling mechanism either; the planner is not strong
  enough (mean < 200) and candidate actions are highly correlated.
- Next: use trust-region SAC planner (Stage7.5 planner_sac 226.4/90%) as the
  base and vary candidate count around it, or mix SAC and diffusion candidates.
