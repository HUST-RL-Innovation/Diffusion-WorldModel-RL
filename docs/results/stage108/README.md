# Stage10.8 Walker2d bootstrap statistics

State-level bootstrap (10k resamples, 54 states per group) for the corrected
Walker2d audit.

## Key intervals

| group | metric | mean | 95% CI |
|---|---|---:|---:|
| TD3BC visited | oracle vs TD3BC | +28.297 | [21.06, 36.03] |
| TD3BC visited | oracle vs IQL | +16.279 | [10.25, 22.56] |
| TD3BC visited | pred4 vs IQL | -18.511 | [-28.81, -8.01] |
| TD3BC visited | pred32 vs IQL | -20.578 | [-30.16, -10.92] |
| TD3BC visited | K32-K4 vs TD3BC | -2.067 | [-9.00, 4.52] |
| planner visited | oracle vs TD3BC | +22.483 | [17.65, 27.57] |
| planner visited | oracle vs IQL | +12.824 | [7.16, 19.31] |
| planner visited | pred4 vs IQL | -13.287 | [-21.75, -4.67] |
| planner visited | pred32 vs IQL | -11.385 | [-18.73, -3.98] |
| planner visited | K32-K4 vs TD3BC | +1.902 | [-4.62, 8.49] |

## Interpretation

- On Walker2d, the **oracle improvement is statistically clear** over both
  TD3BC and IQL.
- The model-selected action is statistically worse than IQL.
- The model-selected action vs TD3BC is not significant on this state sample.
- The K32-K4 difference is **not significant** on Walker2d; unlike Pendulum, the
  Walker audit supports the oracle/scoring gap but not a clean candidate-scaling
  degradation.
- This must be stated honestly in the paper: Walker2d strengthens the
  "candidate availability vs scoring" claim, not the "more candidates always
  hurt" claim.
