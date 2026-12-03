# Stage10.9 Pendulum goal-conditioned candidate pilot

## Question

Does giving the diffusion candidate generator a reachable intermediate goal change
the candidate-scaling failure?

Three generators:

1. existing unconditioned Stage5 diffusion;
2. goal-conditioned deterministic MLP + Gaussian action noise;
3. goal-conditioned diffusion BC.

Goals are future states at H=10 steps in the offline trajectories; at test time
the goal is the upright-at-rest state `[cos=1, sin=0, speed=0]`.

## Closed-loop results (3 evaluation starts x 50 episodes)

| generator | K=4 | K=32 | goal hit K4 | goal hit K32 |
|---|---:|---:|---:|---:|
| existing diffusion | -154.4 | -152.9 | 100% | 100% |
| goal MLP | -900.2 | -840.6 | 14% | 14% |
| goal diffusion | -908.1 | -543.6 | 31% | 46% |
| teacher SAC | -149.2 | — | 100% | — |

## Candidate-pool audit (18 teacher-visited states, K=32 pool, baseline = teacher action)

| generator | K | oracle vs baseline | selected vs baseline |
|---|---:|---:|---:|
| existing | 4 | +0.11 | +0.01 |
| existing | 32 | +0.11 | -0.01 |
| goal MLP | 4 | -0.62 | -0.71 |
| goal MLP | 32 | -0.62 | -0.67 |
| goal diffusion | 4 | -0.57 | -0.66 |
| goal diffusion | 32 | -0.57 | -0.64 |

## Findings

- Goal conditioning, as implemented, did **not** improve candidate coverage:
  the pool oracle is below the teacher baseline for both goal generators.
- It also did not improve selection.
- The goal diffusion's K=32 is much better than its K=4, but still far below
  the unconditioned generator and teacher.
- The existing unconditioned diffusion has a near-baseline pool oracle and no
  meaningful K effect in this state sample.

## Interpretation

This is a negative pilot for the **future-state goal + fixed upright test goal**
formulation:

- training goals are future states from behavior trajectories;
- test goal is upright-at-rest;
- the generated candidates are poor around that test goal.

The experiment does not establish that all goal-conditioned generators fail; it
shows this specific goal-relabeling construction does not improve the candidate
pool or scoring. Before any expansion, the goal construction must be validated
(e.g., test-time goal from a reference policy, or a goal-conditioned value rather
than a goal-conditioned action generator).
