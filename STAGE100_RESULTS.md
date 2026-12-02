# Stage10.0：SAC + 少量 diffusion 候选的方法测试

## 方法

在 Stage9.6 的强 SAC trust-region planner 上，加入少量 diffusion 候选：

- base：4 个 SAC 候选，trust 0.25；
- 额外 M 个 diffusion 候选，使用 trust_diff；
- 所有候选由同一世界模型 + 终端 Q 打分；
- 3 seeds × 50 episodes。

## 结果

| method | diff M | trust_diff | mean | median | success |
|---|---:|---:|---:|---:|---:|
| SAC-only | 0 | — | **228.1** | 247.5 | **91%** |
| mixed | 4 | 0.5 | 223.9 | 242.7 | 83% |
| mixed | 8 | 0.5 | 226.1 | 249.3 | 83% |
| mixed | 4 | 1.0 | 195.4 | 242.7 | 73% |

## 结论

- 加 4/8 个 diffusion 候选没有提升强 SAC planner；
- trust_diff=0.5 时基本中性、略差；
- trust_diff=1.0 时明显变差（195.4），说明放进更多 OOD diffusion 动作有害；
- diffusion 候选没有提供可用多样性；
- **强 planner 不需要 diffusion 候选**。

## 对方法路线的判断

- “SAC proposal 主 + 少量 diffusion 候选”不成立；
- 继续在强 planner 上加 diffusion 模块，收益为负；
- 如果还要做法，应转向：
  1. 状态条件安全/回退（不是候选源混合）；
  2. 学习长期对齐的评分器；
  3. 用 diffusion 做离线数据增广/策略先验，而不是在线候选。

## 下一步

建议停止“混合候选”路线，转做论文级的机制整理和消融；或把 diffusion 放到训练阶段（作为 BC 先验/数据增广），而不是推理阶段候选。
