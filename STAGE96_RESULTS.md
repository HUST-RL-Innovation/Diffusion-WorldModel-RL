# Stage9.6：Lunar trust-region SAC planner 的候选数扫描

## 方法

Stage9.5 用无 trust region 的 SAC 候选，闭环只有 188 左右；这轮改用 Stage7.5
的强 planner：

```text
SAC 候选 + 0.25 trust region + horizon 4
```

扫描 K=4/8/16/32，3 seeds × 50 episodes。

## 结果

| K | mean | median | success | tail<-500 |
|---:|---:|---:|---:|---:|
| 4 | 228.1 | 247.5 | 91% | 0.3 |
| 8 | 232.6 | 249.6 | 92% | 0.0 |
| 16 | 234.2 | 248.5 | 93% | 0.0 |
| 32 | 234.3 | 248.2 | 89% | 0.0 |

## 结论

- 强 trust-region SAC planner 上，K=4→32 **没有退化**，mean 从 228.1 略升到 234.3；
- success 基本持平（91% → 89%），tail 也稳定；
- 这是对“候选越多越差”的**跨任务负结果**：
  - Pendulum 的退化不是候选规模的普遍性质；
  - 它依赖 proposal 质量、trust region、以及“弱 planner 下短期评分偏差”；
- 论文里不能写成“更多候选一定变差”，应写成：
  > 在缺少 trust region / proposal 较弱、且评分与长期回报错配时，扩大候选池会放大错误选择；强 planner + trust region 下该效应消失。

## 下一步

- 在 Pendulum 上做同样的 **trust-region SAC planner** 扫描，确认是否是 trust region 消除了退化；
- 或做“去掉 trust region 的强 SAC planner”对照组，分离 proposal 质量和 trust region 的贡献。
