# Stage10.9：Pendulum goal-conditioned candidate pilot

## 目标

验证 GPT 建议的最小问题：

> 给候选生成器一个可达的中间目标，能否改变“大候选池反而选出更差动作”的现象？

并在同一个评分器下区分：

- 目标条件是否让候选池出现更多好动作；
- 目标条件是否让评分器更容易选中好动作。

## 设置

- Pendulum-v1
- 离线数据：`data/stage64/pendulum/quality_100/train.npz`
- 训练目标：轨迹 H=10 步后的状态
- 测试目标：upright-at-rest `[cos=1, sin=0, speed=0]`
- 三组生成器：
  1. 现有 Stage5 unconditioned diffusion；
  2. goal-conditioned MLP + 高斯动作噪声；
  3. goal-conditioned diffusion BC。
- 同一个 goal-aware short scorer（2-step world model + terminal Q + goal penalty）
- K=4/32；K=4 是 32 池前缀
- 3 个评估起点 × 50 episodes

## 闭环结果

| generator | K=4 | K=32 | goal hit K4 | goal hit K32 |
|---|---:|---:|---:|---:|
| existing diffusion | **-154.4** | **-152.9** | 100% | 100% |
| goal MLP | -900.2 | -840.6 | 14% | 14% |
| goal diffusion | -908.1 | -543.6 | 31% | 46% |
| teacher SAC | -149.2 | — | 100% | — |

## 候选池审计

18 个 teacher 访问状态，K=32 池，baseline = teacher 动作的 80 步回报：

| generator | K | oracle vs baseline | selected vs baseline |
|---|---:|---:|---:|
| existing | 4 | +0.11 | +0.01 |
| existing | 32 | +0.11 | -0.01 |
| goal MLP | 4 | -0.62 | -0.71 |
| goal MLP | 32 | -0.62 | -0.67 |
| goal diffusion | 4 | -0.57 | -0.66 |
| goal diffusion | 32 | -0.57 | -0.64 |

## 结论

**这个 goal-conditioning 实现失败了。**

- 目标条件生成器没有提高候选质量：池 oracle 低于 teacher baseline；
- 也没有提高选择质量；
- goal diffusion 的 K=32 明显好于 K=4，但仍远差于现有 diffusion 和 teacher；
- 现有 unconditioned diffusion 在该状态样本上没有明显 K 退化。

这是一个**方法 pilot 的负结果**，不是“目标条件一定无效”的普遍结论。失败点很清楚：

1. 训练目标是行为轨迹的未来状态；
2. 测试目标是固定的 upright；
3. 两者分布不匹配；
4. 生成器没有真正围绕测试目标产生可用候选。

## 对论文的影响

- 不能把“目标条件候选生成”写成有效方法；
- 可以把该 pilot 作为附录/limitation：**目标条件动作生成不等于目标条件价值预测**；
- 后续若要继续，应先验证目标构造，而不是直接扩到 Lunar/Walker。

## 不建议的下一步

- 不要直接把同一 goal-conditioning 扩到 Lunar/Walker；
- 不要把该 pilot 包装成正结果；
- 不要用它替代当前冻结的 C1–C4 诊断主线。

## 文件

```text
docs/results/stage109/README.md
docs/results/stage109/closed_loop.csv
docs/results/stage109/audit_existing.csv
docs/results/stage109/audit_goal_mlp.csv
docs/results/stage109/audit_goal_diff.csv
scripts/stage109_train_goal_policies.py
scripts/stage109_goal_closed_loop.py
scripts/stage109_goal_audit.py
```
