# Stage9.5 Lunar SAC proposal repair

Lunar diffusion closed-loop was 0% success, so this stage replaces diffusion
candidates with frozen SAC actions + Gaussian action noise and reruns the
closed-loop K scan.

## Setup

- LunarLanderContinuous-v3
- frozen Stage7.5 world model per seed
- frozen SAC teacher; candidates = deterministic SAC action + noisy SAC actions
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

Proposal repair works (0% -> 65-69% success), but K=4 to K=32 does not show the
Pendulum-style degradation. The Lunar planner is still weak (mean < 200) and
SAC candidates are highly correlated.

Next: use the trust-region SAC planner (Stage7.5 planner_sac 226.4/90%) as the
base and vary candidate count around it, or mix SAC and diffusion candidates.
