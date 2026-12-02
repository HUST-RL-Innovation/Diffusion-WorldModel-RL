# Stage10.3：修正 Lunar 反事实审计

## 背景：Stage8.4 不可信

Stage8.4 使用：

```python
env.unwrapped.state = obs
```

但 LunarLander 的 observation 是**归一化后的 8 维向量**，而 Box2D 的物理状态是另一个量；且该属性不是 step 实际使用的状态。  
所以 Stage8.4 的 Lunar oracle 和排序重合率作废。

## 修正协议

- 记录 `(reset_seed, action_prefix, observation)`；
- 每条反事实分支从 `reset(seed)` 开始，**重放动作前缀**；
- 先验证重放后的 observation 和原始状态一致；
- 再执行候选动作，后续接冻结 SAC 80 步；
- true2+Q 使用同一个终端 Q。

验证结果：3 个 seed 的 `max_verify = 0.0`。

## 修正结果（3 seeds × 36 states/group，K=32 diffusion）

| group | pred 80步收益 | true2+Q | oracle | pred-oracle 重合 |
|---|---:|---:|---:|---:|
| SAC visited | -0.419 | +0.296 | +2.158 | 2.8% |
| planner visited | -0.093 | +0.356 | +1.812 | 4.6% |

## 结论

- 修正后的 oracle 收益是 **+1.8~+2.2**，比 invalid 的 +4.5~+7.2 小，但仍显著高于实际选中动作；
- true2+Q 是正的，但远未达到 oracle；
- pred 接近 0/负，pred-oracle 重合接近随机（3.1%）；
- 机制结论保留：

> Lunar 候选池也有可改进空间，但当前评分选不出来。

- 这不替代闭环候选规模证据；闭环证据仍由 Stage9.8/10.2 提供。

## 文件

```text
docs/results/stage103/README.md
docs/results/stage103/lunar_replay_audit_summary.csv
scripts/stage103_lunar_replay_audit.py
```
