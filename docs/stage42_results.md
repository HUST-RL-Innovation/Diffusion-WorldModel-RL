# Stage 4.2：Offline-to-Online SAC 早期策略退化诊断与稳定性改进

> 状态：**正式对照实验已完成（2026-10-09）**。这是 [`stage4.2-diagnostics`](https://github.com/MrZhou-1234/Diffusion-WorldModel-RL/tree/stage4.2-diagnostics) 分支的实验记录；原理与实现细节见 [`stage42_diagnostics.md`](stage42_diagnostics.md)。

## 1. 研究背景与问题

在 Stage4.1 的三类单因素消融中，Hybrid SAC 常从离线初始化的平均 Return 约 `-139` 迅速退化到 `-1000` 左右，经过数千在线步才恢复。单纯调整 BC 约束、离线经验比例、学习率未能稳定解决该问题。因此本阶段针对 **Actor 相对离线策略的偏移**、**Q 值尺度**、**Critic TD 代理误差**、**SAC 温度** 及 **真实在线采样回报** 开展诊断，并设计独立对照干预。

Stage4.2 仍是 Offline-to-Online SAC 基线研究，并未将 World Model 或 Diffusion Policy 接入 SAC 在线更新。

## 2. 对照变体与设置

| 方案 | 在线训练干预 | 科学问题 |
|---|---|---|
| `baseline` | 原 Stage4.1 Online 设置，增加日志 | 严重退化是否可复现？ |
| `q_norm` | 在 Actor 损失中以数据动作 Q 绝对值尺度归一化 Q 项 | 是否能减轻 Actor 被大尺度 Q 项驱动的偏移？ |
| `critic_delay` | 初始 500 步只更新 Critic，不更新 Actor | 是否仅需推迟 Actor 的学习时点？ |
| `actor_anchor` | Actor 对固定 Offline Actor 增加动作锚定约束 | 显式限制偏移是否有效？ |
| `combined` | 联合 Q 归一化、Critic Delay 与 Actor Anchor | 组合能否提供额外收益？ |

- 环境：Gymnasium `Pendulum-v1`（状态 3 维、动作 1 维，200 步/episode）。
- 统一离线预训练模型：`checkpoints/hybrid/offline_stable_offline.pt`；**只使用一个共享的离线预训练随机种子**。
- 在线微调种子：`42, 43, 44`；共 `5 × 3 = 15` 次训练；每组 **10,000 新增在线训练交互步**。
- 策略检查点：`0 / 100 / 250 / 500 / 1,000 / 2,000 / 4,000 / 6,000 / 8,000 / 10,000`。
- 正式评估：各策略检查点分别在同一组 50 个 reset seeds 上运行**确定性策略**；在线采集的**随机策略**真实 Return 单独记录。
- 指标的聚合以**在线训练随机种子为单位**；不把 50 个环境初始种子误当成 50 个独立训练种子。
- Slurm 环境：远程集群 CPU Job Array 并行；每个任务独立日志与 checkpoint，GPU 并非必要条件。

## 3. 正式评估 Return（越高越好）

下表为三个在线训练种子的 `mean_return` 均值；原始全部检查点见 [`stage42_aggregate_curves.csv`](results/stage42_aggregate_curves.csv)。

| 方案 | 0 | 100 | 500 | 1,000 | 2,000 | 4,000 | 10,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | -139.01 | -1150.81 | -1279.35 | -1314.85 | -996.82 | -337.77 | -138.12 |
| `q_norm` | -139.01 | -138.95 | -139.17 | -153.42 | -143.04 | -145.60 | -137.19 |
| `critic_delay` | -139.01 | -139.01 | -139.01 | -1099.02 | -1246.75 | -301.76 | -145.48 |
| `actor_anchor` | -139.01 | -371.74 | -363.82 | -449.29 | -792.70 | -553.70 | -136.21 |
| `combined` | -139.01 | -139.01 | -139.01 | -140.01 | -145.31 | -139.55 | -137.58 |

![Stage4.2 五变体在线 Return 曲线](assets/stage42_return_curves.png)

**主要观察：**

1. `baseline` 在 500 步时降至约 **-1279.35**，表现出明显的早期退化。
2. `q_norm` 在 500 步为 **-139.17**、2,000 步为 **-143.04**，基本维持离线模型初始水平，尤其适合作为后续研究的稳定基线。
3. `critic_delay` 在初始 500 步维持初始 Return，是因为 Actor 未更新；1,000–2,000 步恢复 Actor 更新后仍发生显著退化，不能认为已根治问题。
4. `actor_anchor` 缓解部分早期退化，但不如 `q_norm` 稳定。
5. `combined` 早期同样稳定，却未显示相对于单独 `q_norm` 的明确额外收益。
6. 10,000 步时五种方案最终 Return 接近，**不能据此证明在线训练最终效果显著高于离线初始策略**。

## 4. 真实在线训练回报

真实训练阶段使用 SAC 的随机策略采集环境样本，不能由确定性评估曲线代替；这里从 `model_stage42_online_episodes.csv` 汇总每个训练 episode。

| 变体 | 前 2,000 步训练 Episode 平均 Return | 前 2,000 步严重失败率 | 全程训练 Episode 平均 Return |
|---|---:|---:|---:|
| `baseline` | -1196.61 | 73.3% | -425.37 |
| `q_norm` | -164.39 | 3.3% | -169.58 |
| `critic_delay` | -936.15 | 56.7% | -407.75 |
| `actor_anchor` | -492.92 | 36.7% | -357.18 |
| `combined` | -163.40 | 6.7% | -170.94 |

“严重失败”指完整训练 episode Return `< -500`，属于用于描述的阈值，并非 Pendulum 的官方指标。前 2,000 步，每个变体汇总 `3 × 10 = 30` 个训练 episode；全程 `3 × 50 = 150` 个 episode。各个训练种子的可审核汇总见 [`stage42_online_training_returns_by_seed.csv`](results/stage42_online_training_returns_by_seed.csv)。

这一结果说明：`q_norm` 和 `combined` 的优势并非只出现在确定性评估中，**在线采集期间也明显减少了早期严重失败**。与此同时，`q_norm` 的总体平均训练 Return 也远高于 Baseline。

## 5. 500 步的机制诊断

各项数据为三个在线训练随机种子的均值，来源于固定 probe observations 上的诊断记录。

| 变体（500 步） | Actor Drift MSE | Q Data–Policy Gap | TD Proxy MSE (Q1) | 实际离线采样比例 |
|---|---:|---:|---:|---:|
| `baseline` | 0.4032 | 0.9090 | 1.2086 | 72.27% |
| `q_norm` | 0.0143 | 0.0577 | 1.3268 | 72.27% |
| `critic_delay` | 0.0000 | 0.0528 | 1.5144 | 72.27% |
| `actor_anchor` | 0.1334 | 0.5435 | 1.2596 | 72.27% |
| `combined` | 0.0000 | 0.0528 | 1.5144 | 72.27% |

补充发现：

- `q_norm` 的 500 步 Actor Drift MSE 约为 `0.0143`，而 Baseline 为 `0.4032`；同时 Q Data–Policy Gap 显著减小。与“削弱 Q 项造成的 Actor 偏移”这一假设一致。
- 两者的 TD Proxy MSE (Q1) 分别为 `1.3268` 与 `1.2086`，**500 步时 Q 归一化并未让该代理误差更低**；不能断言它普遍提高了 Critic 拟合质量。
- `critic_delay` 与 `combined` 在 500 步 Actor Drift 为 0，主要由 Critic-only 阶段导致。
- 该检查点各变体实际离线样本比例均约 `72.27%`，因此不能把主要差异简单归因于经验池采样比例。
- 10,000 步时 `q_norm` / `combined` 的 SAC 熵温度 Alpha 均降到约 `0.0007–0.0008`，未来需关注熵收缩与在线探索退化的风险。

> 这些诊断指标与稳定性改进形成一致的关联证据，但不足以单独证明严格的因果机制。未经验证的其他环境上，不能假定效果相同。

## 6. 统计解释与局限性

- 仅有三个在线训练种子（`42,43,44`）；所有实验共享一个离线预训练 checkpoint，**没有覆盖多个独立离线预训练种子的波动**。
- 固定 50 个 reset seeds 的 episode 级重复不等于 50 次独立训练。置信区间应按**训练种子**（或层级分析）组织。
- 多个变体和检查点并行比较带有选择风险；对最优配置的结论仍须独立复现实验。
- 当前只验证 `Pendulum-v1`，没有更复杂环境或多任务泛化实验；当前 World Model / Diffusion Policy 也尚未与 SAC 集成。
- `critic_delay` 初期 Return 与离线模型一致属于**无 Actor 更新**的结构性结果，不应称为训练改善。
- 策略指标需结合实际在线采集 Return 与独立评测，不能只以某个 checkpoint 的 best Return 证明样本效率优势。

## 7. 如何复现

准备数据、权重：

```text
data/pendulum/train.npz
data/pendulum/val.npz
checkpoints/hybrid/offline_stable_offline.pt
```

检查测试：

```bash
python -m pytest -q tests/test_hybrid.py tests/test_stage41.py tests/test_stage42.py
```

已提供的 Slurm 提交脚本（需要预先把 `slurm/` 脚本目录安装到工程根目录）：

```bash
bash slurm/stage42_submit.sh
squeue -u "$USER"
```

纯 Python 串行训练（不使用 Slurm）：

```bash
python scripts/run_stage42.py \
  --variants baseline,q_norm,critic_delay,actor_anchor,combined \
  --seeds 42,43,44 --online-steps 10000 \
  --eval-every 2000 --eval-episodes 10 \
  --output-root runs/stage42_full \
  --checkpoint-root checkpoints/stage42_full
```

Slurm 完成后的统一评估结果默认位于 `runs/stage42_slurm/evaluation/`。也可以手动复评：

```bash
python scripts/evaluate_stage41.py \
  --manifest runs/stage42_slurm/manifest.json \
  --episodes 50 \
  --steps 0,100,250,500,1000,2000,4000,6000,8000,10000 \
  --output-root runs/stage42_slurm/evaluation
```

**不要将 `runs/`、`checkpoints/` 或整个原始 offline `data/` 提交 GitHub。** 本文配套的小型聚合 CSV 可提交到 `docs/results/`；精简实验图可提交到 `docs/assets/`。完整原始日志及模型权重继续在远程集群妥善备份。

## 8. 阶段结论

在当前共享离线 checkpoint、三个在线种子和 `Pendulum-v1` 设置下，**在线 Actor Q 项归一化与大幅减轻早期策略退化、显著减小 Actor 动作漂移同时出现**，且这一改善反映在确定性评估和真实在线训练回报两方面。相比之下，Critic-only 延迟仅把退化推迟，Actor 锚定的单独效果有限，Combined 未证明优于 Q Norm。

后续 Stage5 将以 `q_norm` SAC 为稳定对照，在此基础上分别引入短时域 World Model 预测、Diffusion 多动作候选、价值引导和模型不确定性控制。**Stage4.2 不等于已经实现 World Model + Diffusion RL 的联合算法。**
