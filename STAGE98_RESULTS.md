# Stage9.8：Lunar proposal × trust-region 2×2

## 方法

LunarLanderContinuous-v3，固定 Stage7.5 世界模型/SAC teacher：

- proposal：diffusion vs SAC + 噪声
- trust region：none（trust=100）vs 0.25
- K=4/32
- 3 seeds × 50 episodes

其中 diffusion+trust 的旧数据来自 Stage8.5，SAC 的旧数据来自 Stage9.5/9.6；
本轮补了 diffusion 无 trust 的新单元。

## 结果

| source | trust | K=4 mean | K=4 success | K=32 mean | K=32 success |
|---|---|---:|---:|---:|---:|
| diffusion | none | -164.8 | 1% | **-225.2** | 1% |
| diffusion | 0.25 | -162.2 | 0% | -164.9 | 0% |
| SAC | none | 188.7 | 65% | 180.1 | 69% |
| SAC | 0.25 | **228.1** | **91%** | **234.3** | **89%** |

## 结论

1. Lunar 上 diffusion proposal 太弱，整体到不了 200；但候选规模交互仍然出现：
   - 无 trust：K=4 -164.8 → K=32 **-225.2**；
   - 加 trust 0.25：K=4 -162.2 → K=32 -164.9，退化消失。
2. SAC proposal 下 K=32 不退化；trust 还把整体从 188.7/180.1 提升到 228.1/234.3。
3. 这与 Pendulum 的 Stage9.7 2×2 一致，形成跨任务支持：

> **候选规模退化主要出现在“弱 proposal + 无 trust”的条件；强 proposal 和/或 trust region 会消除或大幅削弱该退化。**

## 对机制论文的意义

现在可以把主张写成条件性机制，而不是绝对规律：

- 条件 A：proposal 弱（diffusion）；
- 条件 B：短期评分与长期回报错配；
- 条件 C：缺少 trust region；
- 三者同时存在时，扩大候选池会放大错误选择；
- 强 proposal 或 trust region 会改变结论。

## 下一步

- 用 paired bootstrap / episode-level CI 给这组 2×2 加统计；
- 或者转方法：SAC proposal 主 + 少量 diffusion 候选，看能否在 228/234 的强 planner 上再提升。
