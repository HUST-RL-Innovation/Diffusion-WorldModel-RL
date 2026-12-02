# Stage10.7–10.8：Walker2d IQL 强基线与 bootstrap

## 1. IQL 强基线

Walker2d（Minari medium）IQL，12k steps，3 seeds。

闭环 100 episodes：

| policy | s43 | s44 | s45 | mean |
|---|---:|---:|---:|---:|
| IQL | 1799.9 | 2299.4 | 563.5 | **1554.2** |
| TD3BC | 532.1 | 1009.1 | 2431.3 | **1324.2** |

高 seed 方差；仅作为强基线参考。

## 2. 状态级 baseline 对照

修正 Walker2d 审计（reset-seed + 动作前缀重放）中，加入 IQL baseline：

| group | oracle vs TD3BC | oracle vs IQL | pred4 vs IQL | pred32 vs IQL |
|---|---:|---:|---:|---:|
| TD3BC visited | +28.30 | +16.28 | -18.51 | -20.58 |
| planner visited | +22.48 | +12.82 | -13.29 | -11.39 |

解释：

- 候选池的 oracle 相对 IQL 仍有 **+12.8~+16.3** 的显著空间；
- 当前评分选出的动作反而比 IQL 差 **-11~-20**；
- Walker2d 上“候选可用、评分选不出”成立。

## 3. Bootstrap（54 states/group）

| group | metric | mean | 95% CI |
|---|---|---:|---:|
| TD3BC visited | oracle vs TD3BC | +28.30 | [21.06, 36.03] |
| TD3BC visited | oracle vs IQL | +16.28 | [10.25, 22.56] |
| planner visited | oracle vs TD3BC | +22.48 | [17.65, 27.57] |
| planner visited | oracle vs IQL | +12.82 | [7.16, 19.31] |
| TD3BC visited | pred4 vs IQL | -18.51 | [-28.81, -8.01] |
| planner visited | pred4 vs IQL | -13.29 | [-21.75, -4.67] |

## 4. 对论文的修正

Walker2d 支持：

- 公开高维任务；
- 强基线 IQL/TD3BC；
- oracle 显著高于两者；
- 当前评分显著差于 IQL。

Walker2d **不支持**：

- K32 相对 K4 的显著退化（CI 跨 0）。

因此正文应写成：

> 候选池中经常存在显著优于强离线基线的动作；当前短期评分选不出这些动作，且在弱 proposal/无约束设置下，扩大候选池会放大选择失败。Walker2d 主要验证“oracle 存在 + 评分失败”，不是 K 规模退化的第三个闭环证据。

## 文件

```text
docs/results/stage107/README.md
docs/results/stage108/README.md
docs/results/stage108/walker_stats.csv
configs/stage107_iql_walker_s43/44/45.yaml
scripts/stage107_make_iql_configs.py
scripts/stage107_eval_walker.py
scripts/stage108_walker_stats.py
```
