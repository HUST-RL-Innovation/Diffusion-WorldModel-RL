# Stage6.3 A/B/C 归因实验结果

> 运行日期：2026-10-22  
> 代码：`scripts/stage63_{a,b,c,aggregate}.py`  
> 结果：`runs/stage63/analysis/`  
> 训练/评估设备：CPU（hepnode0，GPU 被其他任务占用）；A 的 `full_retrain` 与 Stage5 历史
> 结果量级一致（-264 vs -264），但 CPU/GPU 数值差异仍应在报告中注明。

## 0. 结论先行

1. **训练期真正起作用的是 anchor（对冻结 SAC actor 的蒸馏），不是 Q/Imagine。**
   `anchor_only` 与 `full_retrain` 统计上不可区分；`bc_only` 和 `no_anchor` 分别掉约
   104/87 分。Q/Imagine 的边际贡献在 0 附近。
2. **推理期真正起作用的是 trust region；它主要降低灾难性尾部，而不是提升典型回合。**
   `world_full` 无约束 -382、29.7% 回合 < -500；加 trust 后 -215、2.7%。
   但 median 从 -212 变到 -236，说明收益来自“避免大失败”，不是“平均水平更好”。
3. **在 trust 集合内，world-model 完整分数仍然有用。**
   `world_full` 比 `random` 高 40.3 分，比 `q_only` 高 158.2，比 `reward_only` 高 118.9；
   说明“保守集合 + 完整分数”缺一不可。
4. **规划器不能提升强底座。** SAC + `world_full` 在 trust 前后都是 -139.9/-139.7；
   规划器的价值只是把弱 diffusion 底座修回接近 SAC，而不是超过 SAC。
5. **正常 LR 的在线更新仍然不稳定，且没有可靠收益。**
   C 的 SAC 三种子变化为 -15/-251/-8；diffusion final-warmstart 为 -1.2（CI 跨 0），
   planner final-source 为 -4.1。Stage6.1 的 1e-5 版本是 near-no-op（SAC -0.44），
   不是“稳定提升”。

---

## A. 训练侧 6 组匹配消融

3 个训练种子 × 100 个新 reset seed（100000–100099），均值：

| variant | Diffusion RL | WM + trust planner |
|---|---:|---:|
| `full_retrain` | -264.02 | -234.08 |
| `bc_only` | -367.82 | -324.87 |
| `anchor_only` | **-260.80** | **-235.36** |
| `no_anchor` | -350.97 | -313.98 |
| `no_q` | -260.95 | -236.62 |
| `no_imagine` | -266.91 | -241.89 |

相对匹配 `full_retrain` 的配对差（3 seeds，95% CI）：

| variant | Diffusion RL | WM + trust |
|---|---:|---:|
| `bc_only` | -103.81 [-130.26, -77.35] | -90.78 [-121.74, -59.82] |
| `anchor_only` | +3.22 [-11.46, +17.90] | -1.27 [-13.68, +11.14] |
| `no_anchor` | -86.95 [-99.71, -74.19] | -79.89 [-99.36, -60.42] |
| `no_q` | +3.07 [-9.95, +16.09] | -2.54 [-18.08, +13.00] |
| `no_imagine` | -2.89 [-7.65, +1.86] | -7.81 [-17.13, +1.51] |

### 解释

- **anchor 是必要且几乎充分的**：去掉 anchor（`no_anchor`）掉 80–87 分；只留 anchor
  （`anchor_only`）与 full 相同。
- Q 和 Imagine 在 full 的基础上没有可测收益；`no_q` 与 full 相同，`no_imagine` 略低但
  CI 基本跨 0。
- 因此当前 Stage5 目标实际上是一个 **“BC + SAC actor 蒸馏”** 目标；训练期的 world model
  和 Q 项没有成为有效学习信号。这和 Stage5.1 的梯度比例（Q 1.4%、Imagine 0.29%）一致。
- 这也意味着：如果论文主张“Q/world-model 引导的 diffusion RL”，必须先让 Q/Imagine 的
  有效梯度变大；否则方法名不副实。

---

## B. 规划侧 factorial

3 个 seed × 100 episodes（reset seeds 101000–101099）；每个 cell 的均值：

| cell | mean | median | < -500 |
|---|---:|---:|---:|
| diffusion / world_full / no trust | -382.38 | -212.3 | 29.7% |
| diffusion / world_full / trust | **-214.71** | -236.0 | **2.7%** |
| diffusion / random / no trust | -247.15 | -239.4 | 5.7% |
| diffusion / random / trust | -255.00 | -239.5 | 7.7% |
| diffusion / q_only / trust | -372.94 | -243.3 | 28.0% |
| diffusion / reward_only / trust | -333.60 | -351.0 | 15.7% |
| diffusion / first (no ranking) | -246.81 | -239.4 | 4.7% |
| SAC / world_full / no trust | -139.94 | -121.1 | 0% |
| SAC / world_full / trust | -139.72 | -121.1 | 0% |
| warm diffusion / world_full / trust | -218.99 | -236.8 | 2.7% |

关键配对效应：

| comparison | delta | 95% CI |
|---|---:|---:|
| trust on diffusion/world_full | **+167.67** | [+123.32, +212.02] |
| trust on diffusion/random | -7.85 | [-29.14, +13.43] |
| world_full vs random under trust | **+40.30** | [+5.35, +75.24] |
| world_full vs q_only under trust | **+158.23** | [+117.32, +199.14] |
| world_full vs reward_only under trust | **+118.89** | [+58.75, +179.03] |
| trust on SAC/world_full | +0.22 | [+0.21, +0.24] |
| warm diffusion vs source under trust | -4.29 | [-44.79, +36.22] |

### 解释

- **trust region 是主稳定器**：把 `world_full` 的均值从 -382 拉到 -215，把 < -500 的
  尾部从 30% 降到 3%。但 median 反而从 -212 变到 -236：它是在“砍尾部”，不是“提中位数”。
- **无约束的 model-based argmax 比随机还差**：`world_full/no trust` -382 对 random -247。
  说明模型/Q 分数在 OOD 候选上会被 exploit；这是“为什么需要 trust region”的直接证据。
- **在 trust 集合内，world_full 分数仍有用**：比 random 高 40 分；q_only 和 reward_only
  都明显更差，说明“动力学+奖励+不确定性+terminal Q”的组合不能被单独 Q 或单独奖励替代。
- **对强底座没有增益**：SAC + world_full 在 trust 前后都是 -139.9/-139.7；规划器只是
  把弱 diffusion 修回接近 SAC。warm-start diffusion 也没有改变结论（-219 vs -215）。

---

## C. 在线 q_norm 正常 LR 正对照

3 个训练 seed × 100 episodes（reset seeds 110000–110099）：

| metric | q_norm 正常 LR | Stage6.1 1e-5 |
|---|---:|---:|
| `sac_final - sac_source` | **-91.38**（-15.1 / -251.0 / -8.0） | -0.44 |
| `diffusion_final - diffusion_warmstart` | **-1.19**（-7.5 / -2.6 / +6.5） | -4.25 |
| `planner_final - planner_source` | **-4.10**（-2.4 / +8.5 / -18.5） | +9.94 |
| `diffusion_warmstart - diffusion_source` | -0.52 | +5.48 |

- 正常 LR 确实让 SAC 动了（actor drift 0.047–0.078，对比 6.1 的 2.6e-4），但 s44 的
  SAC 从 -151 掉到 -402，s43/s45 掉 8–15 分；没有稳定提升。
- diffusion final 相对 warmstart 没有一致收益；planner 也没有。
- Stage6.1 的 1e-5 版本不是“稳定”，而是 **几乎不更新**（SAC -0.44、drift 2.6e-4），
  所以它不能回答“在线数据有没有价值”。
- 结论：在当前 frozen-teacher / frozen-collection / 2000-step 设定下，在线数据没有可靠
  的正收益；正常 LR 还会在部分 seed 上退化。若继续做在线方向，需要改的是更新规则/数据
  选择，而不是继续微调 LR。

---

## 这些结果对论文/结题的含义

### 现在可以站得住的 claim

1. **“Q/Imagine 引导的 diffusion RL”在当前实现中没有被验证**：梯度被 BC/anchor 压到
   1–2 个数量级以下，消融显示 anchor 才是主因。这是负结果，但证据链完整。
2. **“无约束 model-based 候选选择会伤害 diffusion 策略，trust region 能显著降低尾部”**
   有 3 seeds × 100 episodes 的支持，且机制清楚：约束候选、保留 fallback。
3. **“在 trust 集合内，完整 world-model 分数优于随机/Q-only/reward-only”** 有 +40/+158/
   +119 的配对差，说明“保守集合 + 完整分数”是有效组合。
4. **“规划器不能超过强 SAC 底座”** 也被 SAC factorial 直接证明（-139.9 vs -139.7）。

### 现在不能站得住的 claim

- 不能说“Q/Imagine 训练项带来了收益”——A 直接否定。
- 不能说“world model 训练让 diffusion 更好”——A 的 `no_imagine` 没有明显下降。
- 不能说“online fine-tuning 稳定提升”——C 直接否定；6.1 只是 no-op。
- 不能说“规划超过 SAC”——B 的 SAC 对照否定；它只是修弱底座。

### 对下一步的建议

- 如果目标是 **CCF-A/B**：把 A 的负结果升级成“diffusion RL 的辅助目标梯度失衡”问题，
  做 gradient-balanced 版本；必须在 D4RL 多任务上验证，不能只靠 Pendulum。
- 如果目标是 **结题/CCF-B/workshop**：把 B 的“trust region 降尾部 + world_full 优于
  random”做成主贡献；A/C 作为诚实的机制分析。这个组合已经足够讲一个完整故事。
- 不建议继续做 Stage6.2 的梯度校准；它的诊断设置本身不支持“方向错误造成控制损害”。

---

## 复现

```bash
# A
python scripts/stage63_a.py make-configs
sbatch slurm/stage63_a_train_cpu.sbatch
sbatch --dependency=afterok:<A_TRAIN_ID> slurm/stage63_a_eval_cpu.sbatch

# C
python scripts/stage63_c.py make-configs
sbatch slurm/stage63_c_train_cpu.sbatch
sbatch --dependency=afterok:<C_TRAIN_ID> slurm/stage63_c_eval_cpu.sbatch

# B（只推理；C 的 warm 存在时优先用 C 的 warm）
sbatch slurm/stage63_b_eval_cpu.sbatch

# 汇总
python scripts/stage63_aggregate.py --experiment a
python scripts/stage63_aggregate.py --experiment b
python scripts/stage63_aggregate.py --experiment c
```

GPU 可用时把 `_cpu` 脚本换成同名 GPU 脚本，并把 `--device cpu` 改为 `cuda`。
