# Stage 11.0　Pendulum 目标条件与前瞻步数

本阶段接续 [Stage 10.9](STAGE109_RESULTS.md)。对两个前瞻长度分别使用训练种子 43、44、45。每个种子、方法和候选数量组合运行 30 个闭环回合。下表对三个种子的平均回报等权汇总。

| 前瞻步数 | 方法 | K = 4 | K = 32 |
|---:|---|---:|---:|
| 10 | aligned_diff | -448.15 | -145.51 |
| 10 | aligned_mlp | -182.60 | -154.94 |
| 10 | existing | -145.46 | -139.92 |
| 10 | hindsight_diff | -441.65 | -145.56 |
| 10 | state_diff | -436.91 | -145.54 |
| 64 | aligned_diff | -394.09 | -141.28 |
| 64 | aligned_mlp | -160.57 | -146.93 |
| 64 | existing | -145.46 | -139.92 |
| 64 | hindsight_diff | -397.90 | -141.17 |
| 64 | state_diff | -436.91 | -145.54 |

直接执行教师策略（K = 1）在两组的平均回报均为 −131.73。

[10 步闭环结果](docs/results/stage110/h10/closed_loop_summary.csv) · [64 步闭环结果](docs/results/stage110/h64/closed_loop_summary.csv) · [10 步分支审计](docs/results/stage110/h10/audit_summary.csv) · [64 步分支审计](docs/results/stage110/h64/audit_summary.csv)

用 [实验脚本](scripts/stage110/audit_goal_candidates.py) 重跑需要原始离线数据和冻结权重。各种子的 manifest.json 记录输入哈希和参数。下列命令从已有逐回合记录复算汇总表，使用新建的输出目录。

~~~bash
for h in h10 h64; do
  out="runs/verify_stage110/$h"
  mkdir -p "$out"
  cp -r docs/results/stage110/"$h"/s4[345] "$out/"
  python scripts/stage110/summarize_runs.py "$out"
done
~~~
