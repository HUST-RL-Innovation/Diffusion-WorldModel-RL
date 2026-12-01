# Stage8.2 candidate-pool audit

- 32 diffusion candidates, K=4/8/16/32, same pool
- scores: learned 2-step + Q, true 2-step + Q, true 80-step
- state sources: offline validation, planner-visited nominal, planner-visited gravity 12

Key numbers:

| group | K | learned 2-step | true 2-step + Q | 80-step |
|---|---:|---:|---:|---:|
| validation | 32 | +0.408 | +0.414 | +0.183 |
| visited nominal | 32 | +1.488 | +1.458 | -1.439 |
| visited gravity | 32 | +1.853 | +1.871 | +1.679 |

See `STAGE82_RESULTS.md` and `candidate_audit.csv`.
