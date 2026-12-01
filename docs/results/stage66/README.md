# Stage6.6 uncertainty-gated safe planner

Selected on dev: `safe_0.002` (uncertainty threshold gate with SAC fallback).

Final policy summary:

| policy | nominal | OOD mean | OOD tail<-500 | fallback |
|---|---:|---:|---:|---:|
| planner | -219.5 | -278.3 | 13.07 | 0 |
| sac | -145.6 | -157.4 | 0.80 | 0 |
| safe_0.002 | -145.6 | -157.2 | 0.80 | 17.3% |

The gate recovers planner degradation and matches SAC on average; the gain over
SAC is only +0.19 OOD, so it is a safety fallback rather than a performance
method. Files: `final_report.md`, `final_policy_summary.csv`, `dev_selection.md`,
`latency.*`, and per-task CSVs.
