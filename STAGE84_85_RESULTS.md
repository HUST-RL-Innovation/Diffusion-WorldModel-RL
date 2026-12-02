# Stage8.4 / 8.5：LunarLander 候选审计与闭环 K 扫描

> **注意：Stage8.4 的 Lunar 分支写入了归一化 observation，而不是 Box2D 物理状态，本文件第 1 节数字作废。修正版见 `STAGE103_RESULTS.md` 与 `docs/results/stage103/README.md`。第 2 节闭环 K 扫描不依赖该分支协议。**

## 1. Lunar 候选审计（3 seeds × 36 states/group，K=32）

| 状态来源 | pred 80步收益 | true2+Q 80步收益 | oracle 80步收益 | random 80步 | pred-oracle 重合 |
|---|---:|---:|---:|---:|---:|
| validation | +0.755 | +0.599 | +7.212 | -1.233 | 5.6% |
| SAC visited | +0.060 | 0.000 | +4.481 | +0.315 | 2.8% |
| planner visited | +0.018 | 0.000 | +4.939 | +0.385 | 2.8% |

解释：

- Lunar 的候选池里同样有大幅优于参考动作的 oracle（+4.5~+7.2）；
- 但 pred/true2+Q 几乎选不到；pred-oracle 重合基本等于随机（1/32=3.1%）；
- SAC/planner 访问状态上，random 甚至比 pred 更好；
- 说明 **Pendulum 的“候选池有好动作、评分选不中”现象在 Lunar 也能复现**；
- 但 Lunar 的 diffusion 策略本身很弱，闭环 K 扫描不适合用来判断候选规模效应。

## 2. Lunar 闭环 K 扫描

diffusion planner（trust 0.25，H=4），3 seeds × 50 episodes：

| K | mean | success |
|---:|---:|---:|
| 4 | -162.2 | 0% |
| 8 | -168.3 | 0% |
| 16 | -162.3 | 0% |
| 32 | -164.9 | 0% |

结论：Lunar 的 diffusion planner 全部失败（0% success），K 增大没有可测的增益或退化；**Lunar 闭环不是候选规模效应的有效试验台**，需要更强的 proposal（SAC/专家）或更长的训练后重做。

## 3. 机制结论

- 跨任务审计支持“候选池有 oracle，但评分选不中”；
- Lunar 的闭环失败主要是 diffusion 候选/策略太弱，而不是候选规模；
- Pendulum 的闭环 K 退化仍是目前最强的闭环证据；
- 下一步应先在 Lunar 上提升 proposal 质量，或改用 **候选池 + oracle 统计**做机制验证，而不是直接跑闭环 K。
