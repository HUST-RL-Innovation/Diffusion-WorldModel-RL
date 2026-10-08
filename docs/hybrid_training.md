# Stage4：固定离线数据预训练 → 少量在线交互微调（SAC 版本）

## 范围

这是一套**可运行、可比较的算法框架原型**，不是已经完成的世界模型+扩散融合算法，也不是论文原创新算法。它保持 Stage3.5 的 SAC、World Model、Diffusion BC 原实现不变，在旁边新增可独立运行的 `HybridSACAgent` 与训练流程。

三种对照模式：

| 模式 | Offline training | Online training interactions | 用途 |
|---|---|---|---|
| `offline` | ✓ | 0 | 检验离线预训练单独能学到什么 |
| `hybrid` | ✓ | 严格受 `online.environment_steps` 约束 | 核心离线-在线混合流程 |
| `online_only` | ✗ | 与 hybrid 相同 | 严格等在线训练交互预算的 SAC 对照 |

**所有模式的最终评测还会调用环境，评估交互单独统计。** `training env steps` 不包括评价消耗的 `evaluation env steps`，不能把“总交互成本”误写成训练预算。

## 算法结构

1. **Offline dataset**：复用 Stage3 的 `train.npz`。`val.npz` 只做数据兼容性校验与留出集诊断；`test.npz` 从不参与训练。`terminals` 用于停止 bootstrap，`timeouts` 单纯表示截断。
2. **BC warmup**：先对高斯 actor 的 deterministic mean 做监督行为克隆（以环境 action half-range 归一化 MSE），让 actor 学到数据行为分布中的典型动作。
3. **Offline regularized SAC**：双 Q Bellman backup + entropy objective；增加 `(a)` BC actor 约束，`(b)` CQL-inspired 简化保守惩罚：对随机/actor 候选动作的 Q 使用 log-mean-exp，并减去数据动作 Q。这是保守正则的教学实现，**并非与标准 CQL 的论文训练细节完全一致**。
4. **Online fine-tuning**：基于同一 actor/critic 权重继续学习；随机采集新交互；固定数据与在线 buffer 混合采样；BC/CQL 权重和离线比例线性衰减。
5. **Evaluation**：固定不同于训练的 reset seed；保存 offline_end、online best、online last；外部脚本对各模式相同 50 个 seeds 做 paired comparison。

### Offline 目标示意

Critic:

\[
L_Q = \sum_{i=1}^2 \mathbb E[(Q_i(s,a)-y)^2]
   +\lambda_{cql}\sum_{i=1}^2\left[\log\operatorname{meanexp}_{\tilde a} Q_i(s,\tilde a) - Q_i(s,a_{data})\right]
\]

Actor:

\[
L_\pi=\mathbb E[\alpha\log\pi(a|s)-\min_i Q_i(s,a)]
        +\lambda_{bc}\mathbb E[\Vert\pi_{det}(s)-a_{data}\Vert_{normalized}^2]
\]

Online 时 \(\lambda_{bc},\lambda_{cql}\) 随交互进展衰减，离线采样比例也随时间衰减。

注意：当前代码不是正式的 TD3+BC、IQL 或 Diffusion-QL，也没有引入 World Model imagined rollout；未来可以复用同一数据和预算接口接入这些算法。

## 运行前的准备

```powershell
conda activate rl_env
cd D:\code\Diffusion-WorldModel-RL
pip install -r requirements.txt
```

确保以下数据已经存在：

```text
data/pendulum/train.npz
data/pendulum/val.npz
```

如果没有，先运行已有的：

```powershell
python scripts/collect_dataset.py --config configs/dataset_pendulum.yaml
```

不要每个 mode 都重新采一份数据。应当使用**同一个冻结的离线数据集**。

## 运行最小检查（强烈建议）

```powershell
python scripts/train_hybrid.py --config configs/hybrid_pendulum.yaml --mode hybrid --run-name hybrid_smoke --warmup-updates 5 --offline-updates 10 --online-steps 20
```

确认输出目录：

```text
checkpoints/hybrid/hybrid_smoke_offline.pt
checkpoints/hybrid/hybrid_smoke_best.pt
checkpoints/hybrid/hybrid_smoke_last.pt
runs/hybrid/hybrid_smoke_training.csv
runs/hybrid/hybrid_smoke_evaluations.csv
runs/hybrid/hybrid_smoke_summary.json
```

## 三种正式实验

```powershell
# 纯离线（不做 online training，但会有 offline_end evaluation 交互）
python scripts/train_hybrid.py --mode offline --config configs/hybrid_pendulum.yaml

# Offline → Online 混合微调
python scripts/train_hybrid.py --mode hybrid --config configs/hybrid_pendulum.yaml

# 从零在线 SAC，对照采用相同的 online environment step 数
python scripts/train_hybrid.py --mode online_only --config configs/hybrid_pendulum.yaml
```

默认 `offline` 训练包括 1500 个 BC warmup updates + 12000 个离线 SAC updates；`hybrid` 再额外执行 10000 次真实训练交互；`online_only` 同样只使用 10000 次真实训练交互。**计算预算不完全相同**：hybrid 还有额外的 offline gradient updates，结论应区分“在线样本效率”与“总计算效率”。

比较 50 个同 seed episodes：

```powershell
python scripts/compare_hybrid.py --config configs/hybrid_pendulum.yaml --checkpoints checkpoints/hybrid/offline_offline.pt checkpoints/hybrid/hybrid_best.pt checkpoints/hybrid/online_only_best.pt --labels offline hybrid online_only --reference hybrid --episodes 50
```

结果写入：

```text
runs/hybrid/compare.csv
runs/hybrid/compare.json
```

## 数据和评估原则

- `train.npz` 是训练来源；`val.npz` 用于留出集诊断；最终策略通过环境 reset seeds 评测，不直接用 `test.npz` 参与 actor/critic 更新。
- 各模式使用固定数据、相同评估 seeds，但 `online_only` 完全不使用离线经验。
- 保存 best 与 last，避免 SAC 后期策略退化时只报告最终 checkpoint。
- `terminal=True` 才停止 critic target bootstrap；`timeout=True` 不等于 terminal。
- train_online_steps 为算法采样计数，evaluation_env_steps 是额外计数，两个量不要混淆。
- 最终论文还需要不同训练 seeds、更多环境、不同 dataset quality、离线数据生成成本、算力成本、公平调参协议和统计显著性分析。

## 下一阶段

基于此接口：

- 引入 TD3+BC / IQL / Diffusion-QL 作为 offline baselines；
- 比较固定在线预算下的 fine-tuning sample efficiency；
- 世界模型 imagined transitions 要**单独标记数据来源和不确定性**，不能直接混为真实环境 transition；
- 增加按 uncertainty / horizon 控制 imagined rollout 的实验。

## 数据来源与“少量交互”声明

当前 `data/pendulum` 由此前训练过的 SAC 行为策略采集，因此离线数据**不等于现实中无成本获取的数据**。历史 SAC training 使用过 50000 个训练环境 step，并额外进行了 40000 个 transition 的离线数据采集（及 SAC 的评估交互）。Stage4 的 `online_training_env_steps=10000` 仅代表新增微调交互，不包含前期构建行为策略与数据的代价。报告中应同时标注这两种口径。纯离线 / 混合 / 纯在线三个模式所用总梯度更新量也不同，不能仅凭 10000 step 在线表现就推断总算力效率更好。
