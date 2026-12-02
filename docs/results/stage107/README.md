# Stage10.7 Walker2d IQL baseline

## Training

- IQL (expectile V + AWR + BC stabilizer), 12k steps, batch 256
- data: Minari Walker2d medium, obs 17 / action 6
- checkpoints: `checkpoints/stage107/iql_walker_s{43,44,45}.pt`
- configs: `configs/stage107_iql_walker_s{43,44,45}.yaml`

## Closed-loop returns (100 episodes per seed)

| policy | s43 | s44 | s45 | mean |
|---|---:|---:|---:|---:|
| IQL | 1799.9 | 2299.4 | 563.5 | **1554.2** |
| TD3BC | 532.1 | 1009.1 | 2431.3 | **1324.2** |

High seed variance; this is a reference baseline, not a tuned SOTA.

## State-level baseline in the audit

- IQL baseline branch: 95.6 (TD3BC-visited states), 59.3 (planner-visited states)
- oracle improvement over IQL: **+16.3 / +12.8**
- pred selected improvement over IQL: **-18.5 / -13.3**
- true2+Q over IQL: **-17.6 / -12.6**

So even against a strong IQL baseline, the candidate pool contains large
improvements, but the current scorer selects actions worse than IQL.
