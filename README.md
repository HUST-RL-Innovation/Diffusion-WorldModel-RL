# Diffusion-WorldModel-RL

HUST-CS 大创项目：**基于世界模型的扩散式强化学习算法研究**。

当前仓库按逐阶段方式推进：

- **Stage 1**：toy 环境最小闭环，理解 `(s, a, r, s')`、世界模型与 Diffusion BC。
- **Stage 2**：固定离线数据集、按 episode 划分 train/val/test、加入 MLP BC、world-model 多步 rollout 评测与统一策略评估。
- **Stage 3**：接入 Gymnasium `Pendulum-v1`，重构连续动作环境接口，实现完整 SAC baseline，并用训练好的 SAC 采集 Pendulum 离线数据，再训练 World Model / MLP BC / Diffusion BC。
- **Stage 3.5**：诊断 World Model 多步预测误差、物理约束偏离与 Diffusion BC 动作采样分散问题。
- **Stage 4**：构建离线预训练、在线混合微调、纯在线对照三模式统一训练框架。
- **Stage 4.1**：复用稳定离线 checkpoint，完成在线 BC 约束、离线采样比例、在线学习率三组多在线种子消融，记录训练前期性能退化。
- **Stage 4.2**：完成早期退化诊断与五变体在线稳定性对照，记录 15 次在线训练及 50-episode 统一评估，发现在线 Q 项归一化可明显缓解早期策略退化。

> **当前阶段：Stage 4.2（早期退化诊断与正式对照实验已完成）。** 既有 world model 仍为 **deterministic latent dynamics**，并非完整 Dreamer RSSM；diffusion policy 仍为 **Diffusion Behavior Cloning**，并非 Diffusion-QL。Stage4 目前是基于 SAC 的离线—在线混合训练基线，还没有完成 World Model + Diffusion RL 的最终融合。

**阶段导航**：[Stage4.2 完整实验结果](#stage-42早期策略退化诊断正式实验已完成) · [环境安装](#1-环境安装) · [Stage 3 SAC](#4-stage-3apendulum-v1--sac) · [Stage 3.5 诊断](#stage-35-diagnostics-before-offline-rl) · [Stage 4 混合训练](#stage-4离线在线混合的强化学习算法框架) · [Stage 4 稳定性修复](#stage-4-稳定性修复与实际实验结果) · [Stage 4.1 消融](#stage-41offline-to-online-sac-消融实验已完成)

**数据与复现原则**：`data/`、`checkpoints/`、`runs/` 为本地实验产物，不应直接提交训练数据或权重到 Git。复现实验前需要先生成离线数据集和相应模型检查点。Stage4 的 `online_training_env_steps` 仅表示当轮新增训练交互，历史 SAC 训练、数据采集与策略评估的交互均需单独记录。

## 1. 环境安装

推荐 Python 3.10：

```bash
conda create -n rl_env python=3.10 -y
conda activate rl_env
pip install -r requirements.txt
# 如需运行测试
python -m pip install -r requirements-dev.txt
```

如果需要 CUDA，请先按照 PyTorch 官方方式安装与你本机 CUDA 匹配的 PyTorch，再安装其余依赖。

Stage 3 新增 `Gymnasium + classic-control`，用于 `Pendulum-v1`。

## 2. 基础 smoke test

先确认 Stage 1/2/3 的核心模型都能 forward/backward：

```bash
python test_env.py
```

检查 Pendulum 环境接口：

```bash
python scripts/check_env.py --env Pendulum-v1
```

正常情况下应看到：

```text
obs_dim: 3
 action_dim: 1
 action_low: [-2.0]
 action_high: [2.0]
 environment smoke test passed
```

## 3. Stage 2：toy 固定数据闭环

原有 toy 流程仍然保留：

```bash
python scripts/collect_dataset.py
python scripts/train_world_model.py
python scripts/evaluate_world_model.py
python scripts/train_mlp_bc.py
python scripts/train_policy.py
python scripts/evaluate_policy.py --episodes 50 --policies random,heuristic,mlp,diffusion
```

## 4. Stage 3A：Pendulum-v1 + SAC

### 4.1 训练 SAC

```bash
python scripts/train_sac.py --config configs/sac_pendulum.yaml
```

默认训练 50,000 environment steps，并定期做 deterministic evaluation。最佳 checkpoint：

```text
checkpoints/sac_pendulum.pt
```

最后一步 checkpoint：

```text
checkpoints/sac_pendulum_last.pt
```

SAC 中保留了 `terminated` 与 `truncated` 的区别：**time-limit truncation 不会被当成真正 MDP terminal**，因此 Bellman target 可以正确 bootstrap。

### 4.2 单独评估 SAC

```bash
python scripts/evaluate_sac.py \
  --config configs/sac_pendulum.yaml \
  --checkpoint checkpoints/sac_pendulum.pt \
  --episodes 20
```

结果同时保存到：

```text
runs/sac_evaluation.csv
```

## 5. Stage 3B：用 SAC 生成固定 Pendulum offline dataset

SAC 训练完成后：

```bash
python scripts/collect_dataset.py \
  --config configs/dataset_pendulum.yaml
```

默认生成 200 个 episode，并按完整 trajectory 划分：

```text
data/pendulum/train.npz
 data/pendulum/val.npz
 data/pendulum/test.npz
```

每条 transition 现在额外区分：

```text
dones      = terminated OR truncated，表示 episode 边界
terminals  = 真正环境终止
 timeouts   = 时间上限导致的截断
```

后续 offline RL 应优先使用 `terminals` 做 Bellman bootstrap mask。

## 6. Stage 3C：Pendulum World Model / BC / Diffusion BC

### 6.1 World Model

```bash
python scripts/train_world_model.py \
  --config configs/world_model_pendulum.yaml
```

评估：

```bash
python scripts/evaluate_world_model.py \
  --checkpoint checkpoints/world_model_pendulum.pt \
  --dataset data/pendulum/test.npz \
  --horizons 1,5,10,20,40,80 \
  --output-prefix world_model_pendulum_rollout
```

### 6.2 MLP Behavior Cloning

```bash
python scripts/train_mlp_bc.py \
  --config configs/mlp_bc_pendulum.yaml
```

### 6.3 Diffusion Behavior Cloning

```bash
python scripts/train_policy.py \
  --config configs/diffusion_pendulum.yaml
```

Stage 3 开始后，BC 和 Diffusion 都从环境自动读取动作上下界。Diffusion 在内部把真实动作归一化到 `[-1, 1]` 做加噪/去噪，采样后再映射回环境动作范围；因此 Pendulum 的 `[-2, 2]` 不会再被错误裁剪成 `[-1, 1]`。

### 6.4 统一比较

```bash
python scripts/evaluate_policy.py \
  --config configs/diffusion_pendulum.yaml \
  --episodes 50 \
  --policies random,heuristic,mlp,diffusion,sac
```

会同时输出 mean/std，并保存逐 episode、相同 reset seed 下的 paired return：

```text
runs/policy_returns_pendulum_v1.csv
```

## 7. Stage 3 新目录

```text
configs/
├── sac_pendulum.yaml
├── sac_toy_smoke.yaml
├── dataset_pendulum.yaml
├── world_model_pendulum.yaml
├── mlp_bc_pendulum.yaml
└── diffusion_pendulum.yaml

envs/
├── register.py          环境创建；toy / Gymnasium 解耦
├── wrapper.py           reset/step、terminated/truncated、数据采集
├── specs.py             obs/action 维度与动作上下界
└── policies.py          toy 与 Pendulum 的环境专属 heuristic

models/
└── sac/
    ├── networks.py      Squashed Gaussian Actor + Q Network
    ├── agent.py         SAC Bellman / actor / alpha / target update
    └── checkpoint.py    SAC checkpoint 重建

utils/
└── replay_buffer.py     在线 SAC replay buffer

scripts/
├── check_env.py
├── train_sac.py
├── evaluate_sac.py
└── ...
```

## 8. Stage 3 阶段总结与后续研究边界

Stage 3 完成后，你们将拥有：

```text
真实 Gymnasium 连续控制环境
+ 在线 SAC baseline
+ 固定 offline dataset
+ World Model
+ MLP BC
+ Diffusion BC
+ paired evaluation
```

Stage 3 当时规划的后续路线（Stage4 混合训练框架已在本分支实现，但 TD3+BC、IQL、Diffusion-QL 等仍待完成）：

```text
TD3+BC / IQL
        ↓
Diffusion-QL
        ↓
World Model imagined rollout
        ↓
World Model + Diffusion RL
        ↓
RSSM / uncertainty / rollout-error-aware 改进
```

不要在 Stage 3 直接把所有后续模块一次性加入；先确保 SAC 能稳定学习、Pendulum offline dataset 可复现、MLP/Diffusion baseline 公平可比。

## Stage 3.5: diagnostics before offline RL

Stage 3.5 does not replace the Stage 3 models. It adds diagnostics for the two
observed failure modes: long-horizon world-model drift and the large performance
gap between MLP BC and stochastic Diffusion BC on Pendulum-v1.

### 1. Inspect the fixed Pendulum dataset

```bash
python scripts/analyze_dataset.py \
  --dataset-dir data/pendulum \
  --output runs/pendulum_dataset_returns.csv
```

This reports train/validation/test episode-return statistics and saves one row
per episode. The current dataset was collected from stochastic SAC plus action
noise, so its action targets are not identical to the deterministic SAC policy.

### 2. World-model error diagnosis

```bash
python scripts/evaluate_world_model.py \
  --checkpoint checkpoints/world_model_pendulum.pt \
  --dataset data/pendulum/test.npz \
  --horizons 1,5,10,20,40,80 \
  --output-prefix world_model_pendulum_rollout \
  --env-id Pendulum-v1 \
  --trajectory-steps 80
```

In addition to total MSE, Stage 3.5 reports per-dimension MSE for
`[cos(theta), sin(theta), theta_dot]`, the Pendulum manifold violation
`|cos^2(theta)+sin^2(theta)-1|`, and wrapped angle error. It also saves a true
vs predicted open-loop trajectory.

### 3. Diffusion action diagnostics

```bash
python scripts/evaluate_diffusion_diagnostics.py \
  --config configs/diffusion_pendulum.yaml \
  --dataset data/pendulum/test.npz \
  --mlp-checkpoint checkpoints/mlp_bc_pendulum.pt \
  --diffusion-checkpoint checkpoints/diffusion_pendulum.pt \
  --sac-checkpoint checkpoints/sac_pendulum.pt \
  --samples-per-state 16 \
  --max-states 2000
```

The script compares MLP BC, one stochastic diffusion sample, the mean of K
independent diffusion samples, and the deterministic SAC teacher. It also
reports within-state diffusion sample standard deviation, action-bound
saturation, and a diagnostic best-of-K error.

### 4. Closed-loop stochastic-vs-mean diffusion comparison

```bash
python scripts/evaluate_policy.py \
  --config configs/diffusion_pendulum.yaml \
  --episodes 50 \
  --policies mlp,diffusion,diffusion_mean,sac \
  --diffusion-samples 8 \
  --reference sac
```

`diffusion_mean` averages K independent diffusion action samples before sending
the action to the environment. It is a diagnostic policy rather than a new
training algorithm. If it is much better than ordinary stochastic diffusion,
then sampling variance is an important contributor to the control-performance
gap.

### 5. Optional diffusion ablations

`train_policy.py` now supports independent checkpoint/log names and diffusion
step overrides, so ablation runs do not overwrite the main checkpoint.

Training-length examples:

```bash
python scripts/train_policy.py --config configs/diffusion_pendulum.yaml --steps 5000  --checkpoint-name diffusion_pendulum_5k.pt  --run-name diffusion_pendulum_5k
python scripts/train_policy.py --config configs/diffusion_pendulum.yaml --steps 20000 --checkpoint-name diffusion_pendulum_20k.pt --run-name diffusion_pendulum_20k
```

Diffusion-step examples:

```bash
python scripts/train_policy.py --config configs/diffusion_pendulum.yaml --steps 10000 --num-diffusion-steps 8  --checkpoint-name diffusion_pendulum_t8.pt  --run-name diffusion_pendulum_t8
python scripts/train_policy.py --config configs/diffusion_pendulum.yaml --steps 10000 --num-diffusion-steps 32 --checkpoint-name diffusion_pendulum_t32.pt --run-name diffusion_pendulum_t32
```

Evaluate an ablation checkpoint with:

```bash
python scripts/evaluate_policy.py \
  --config configs/diffusion_pendulum.yaml \
  --diffusion-checkpoint checkpoints/diffusion_pendulum_20k.pt \
  --episodes 50 \
  --policies diffusion,sac \
  --reference sac
```

---

## Stage 4：离线—在线混合的强化学习算法框架

**在已有 Stage3.5 上新增，不覆盖之前 SAC / World Model / Diffusion 的训练流程。**

本阶段实现：

```text
Pendulum 固定离线数据（train.npz）
       ↓
Actor 行为克隆 warmup
       ↓
带 BC + 简化保守 Q 惩罚的离线 SAC
       ↓
离线 checkpoint
       ↓
环境在线采样（严格记录训练交互步数）
       +
离线/在线 replay 混合采样（比例逐步衰减）
       ↓
逐步减弱离线 BC / 保守 Q 正则
       ↓
同 seed 评测：offline / hybrid / online_only
```

启动前需要 Stage3 采集的：

```text
data/pendulum/train.npz
data/pendulum/val.npz
```

快速检查：

```powershell
python scripts/train_hybrid.py --mode hybrid --config configs/hybrid_pendulum.yaml --run-name hybrid_smoke --warmup-updates 5 --offline-updates 10 --online-steps 20
```

正式运行：

```powershell
python scripts/train_hybrid.py --mode offline --config configs/hybrid_pendulum.yaml
python scripts/train_hybrid.py --mode hybrid --config configs/hybrid_pendulum.yaml
python scripts/train_hybrid.py --mode online_only --config configs/hybrid_pendulum.yaml
```

评估：

```powershell
python scripts/compare_hybrid.py --config configs/hybrid_pendulum.yaml --checkpoints checkpoints/hybrid/offline_offline.pt checkpoints/hybrid/hybrid_best.pt checkpoints/hybrid/online_only_best.pt --labels offline hybrid online_only --reference hybrid --episodes 50
python scripts/plot_hybrid.py
```

主要输出：

```text
checkpoints/hybrid/{mode}_offline.pt     # offline / hybrid 的离线完成 checkpoint
checkpoints/hybrid/{mode}_best.pt        # hybrid / online_only 评估最高 checkpoint
checkpoints/hybrid/{mode}_last.pt        # hybrid / online_only 最后 checkpoint
runs/hybrid/{mode}_training.csv
runs/hybrid/{mode}_evaluations.csv
runs/hybrid/{mode}_summary.json
runs/hybrid/compare.csv
runs/hybrid/compare.json
runs/hybrid/learning_curve.png
```

详细算法、数据来源、预算口径、对照方法和注意事项见 [docs/hybrid_training.md](docs/hybrid_training.md)。

**重要的样本效率限定**：此处报告的 0 / 10000 等在线训练步数指这一轮**新增**的训练交互。原始离线数据来自此前受在线交互训练的 SAC 策略，再采集了 40000 条 transition；这些历史数据并不是“免费”的。若研究总真实交互成本、论文级样本效率，必须计入离线数据的采集成本和行为策略的训练成本，并且另行统计评价交互。

此版不包含完整 Dreamer/RSSM、Diffusion-QL 或 World Model imagined rollout；这些是后续研究模块。


---

## Stage 4 稳定性修复与实际实验结果

本分支 `stage4-offline-stability-fix` 在 `stage4-hybrid-training` 的基础上修复了纯离线训练中出现的严重策略退化。Stage1–3.5 的相关模块和数据流程保持兼容。修复说明详见 [`docs/offline_divergence_fix.md`](docs/offline_divergence_fix.md)。

### 1. 首版问题和修复机制

首版纯离线训练结束后：

- held-out action MSE = **1.713541**；
- 10-episode Mean Return = **-1306.844**；
- BC warmup loss 一度降到约 0.03，但后续 Actor-Critic 更新中 BC loss 上升，导致策略偏离原有行为。

对照源码采取以下修改：

1. **缩放 Actor 的 Q 项**：可选启用（配置中默认启用）对 `-Q` 项的尺度归一化，防止 Q 值数量级增长淹没 BC 正则；该处理不改变 Critic 的 Bellman 目标。
2. **留出集行为误差诊断**：每 500 次离线更新在 `val.npz` 上测动作 MSE，训练时不使用 `test.npz`。
3. **保护检查点**：分别保存 BC warmup、离线末尾和验证集 MSE 选中的 checkpoint，并恢复对应优化器状态，之后才能开始在线微调。
4. **行为漂移早停**：如果验证 MSE 连续数次超过 warmup 基线的设置阈值，则终止当前离线更新。
5. **日志扩充**：记录 `q_data`、`q_pi`、`q_weight` 与 `val_action_mse` 等指标。

其中 Actor 中的 Q 项仅进行尺度归一化，算法仍是带 BC 与简化保守 Q 正则的 SAC 框架，并**不是完整 CQL**。以验证集动作 MSE 选择 checkpoint 是保护行为的一种机制，**并不能单独证明强化学习策略改进优于纯 BC**。

### 2. 推荐环境与数据检查

```powershell
conda activate rl_env
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q tests/test_hybrid.py
```

确保以下两个文件存在：

```text
data/pendulum/train.npz
data/pendulum/val.npz
```

如果尚未收集数据，先依照 Stage3 的 SAC 训练与 `collect_dataset.py` 命令生成；不要用 `test.npz` 更新 Actor 或 Critic。

### 3. 复现实验：三种模式

建议使用独立 `--run-name`，避免覆盖首版失败实验日志：

```powershell
# 纯离线：1500 次 BC 预热 + 12000 次离线更新
python scripts/train_hybrid.py --mode offline --config configs/hybrid_pendulum.yaml --run-name offline_stable

# 离线预训练后，再增加 10000 步在线微调
python scripts/train_hybrid.py --mode hybrid --config configs/hybrid_pendulum.yaml --run-name hybrid_stable

# 不使用离线数据，从零在线训练 10000 步
python scripts/train_hybrid.py --mode online_only --config configs/hybrid_pendulum.yaml --run-name online_only_stable
```

保存的典型模型文件：

```text
checkpoints/hybrid/offline_stable_warmup.pt
checkpoints/hybrid/offline_stable_offline_last.pt
checkpoints/hybrid/offline_stable_offline.pt   # selected offline checkpoint

checkpoints/hybrid/hybrid_stable_offline.pt
checkpoints/hybrid/hybrid_stable_best.pt
checkpoints/hybrid/hybrid_stable_last.pt

checkpoints/hybrid/online_only_stable_best.pt
checkpoints/hybrid/online_only_stable_last.pt
```

**注意：** 上面的 `offline_stable_offline.pt` 是使用留出集动作 MSE 选出的离线模型；`offline_stable_offline_last.pt` 才是最后一次离线梯度更新的模型。论文或汇报中须注明 checkpoint 选择方法。

### 4. 统一 50-episode 评估

为了公平比较，使用 50 个相同初始状态种子进行配对评估。推荐首先比较最终模型（10,000 步在线预算）：

```powershell
python scripts/compare_hybrid.py --config configs/hybrid_pendulum.yaml --checkpoints checkpoints/hybrid/offline_stable_offline.pt checkpoints/hybrid/hybrid_stable_last.pt checkpoints/hybrid/online_only_stable_last.pt --labels offline hybrid online_only --reference hybrid --episodes 50
```

再比较训练期间按评估回报选择的最佳模型：

```powershell
python scripts/compare_hybrid.py --config configs/hybrid_pendulum.yaml --checkpoints checkpoints/hybrid/offline_stable_offline.pt checkpoints/hybrid/hybrid_stable_best.pt checkpoints/hybrid/online_only_stable_best.pt --labels offline hybrid online_only --reference hybrid --episodes 50
```

`compare_hybrid.py` 默认写入：

```text
runs/hybrid/compare.csv
runs/hybrid/compare.json
```

**连续执行两条评估命令时，后一次可能覆盖前一次的输出。** 如需保存两组结果，运行第一条命令后先复制 `compare.csv/json` 为 `compare_final.csv/json`，再执行第二条命令。

### 5. 已完成的 Pendulum-v1 实测结果

**实验条件：** SAC 生成的同一份固定离线训练数据 28,000 transitions；单个训练随机种子 `42`；每个最终策略在相同 50 个环境初始种子下 deterministic evaluation；Return 越高（越接近 0）越好。

| 方法 / checkpoint | 新增在线训练交互 | Mean Return | Episode Std |
| --- | ---: | ---: | ---: |
| Offline（selected） | 0 | -139.013 | 91.609 |
| Hybrid（last） | 10,000 | -141.756 | 90.419 |
| Online-only（last） | 10,000 | -136.866 | 88.848 |
| Hybrid（best） | 6,000 | -141.256 | 88.167 |

以 Hybrid(last) 为参考的逐 episode 配对差值：

| 对照 | Mean Return 差 | 近似 95% CI |
| --- | ---: | --- |
| Offline − Hybrid(last) | +2.743 | [-2.689, +8.175] |
| Online-only − Hybrid(last) | +4.889 | [-1.963, +11.741] |

以上两个区间均包含 0。**在当前单个训练种子、50 个配对评估 episode 的设置下，没有证据证明三种方法最终性能存在显著差异。**

Online-only 后期追上 Hybrid；Hybrid 在早期新增在线交互较少时展示出较好的初步均值，但训练期间检查点仅评估 10 个 episode，不能据此认定具备统计显著的在线样本效率优势。

**交互成本与公平性：** Hybrid/Offline 已使用既有 SAC 生成的离线数据；该数据的生成与之前 SAC 训练都需要真实环境交互，不等于零成本数据。Stage4 的 `online_training_env_steps=10000` 是新增训练交互，不包含前期行为策略训练、数据采集和评估交互；Hybrid 与 Online-only 的总计算量也不同。

### 6. 当前结论与下一步

- **框架已完成基础功能验证**：纯离线训练、离线—在线微调、从零在线训练、训练/评估交互计数、checkpoint 和统一评估都能运行。
- **稳定性修复有效**：严重离线行为漂移已被缓解，纯离线策略恢复到有效控制水平。
- **尚未证明在线微调改进性能**：最终 Hybrid 未显著优于 Offline 或 Online-only。
- **Stage4.1 已完成**：离线样本混合占比、在线 BC 约束、在线学习率的消融，并增加独立训练种子；`stage4.1-ablations` 已包含对应代码与真实实验报告（见下方）。
- **长期主线**：在可信离线—在线基线上引入 Diffusion-QL、World Model imagined rollout、uncertainty-aware rollout 等模块，形成新的实验检验与创新研究问题。

> 当前实现是 SAC + BC + 简化保守 Q 正则的研究原型，**不是**完整 Dreamer/RSSM、Diffusion-QL，也**不是**已经完成的 World Model + Diffusion RL 算法。

---

## Stage 4.1：Offline-to-Online SAC 消融实验（已完成）

### 1. 背景与目标

Stage4 稳定版的单训练种子 Hybrid 最终未明确优于 Offline，故 Stage4.1 在 **同一已选离线策略** 上进行控制变量实验，排查在线微调时的早期崩溃与最终性能瓶颈。该阶段**仍是 SAC + BC + 简化保守 Q 正则的基线**；没有把 World Model 或 Diffusion Policy 接入在线 SAC。

### 2. 实验设计与统计口径

- 环境：`Gymnasium Pendulum-v1`，每回合时间上限 200 步，Return 越高越好。
- 固定离线初始化：`checkpoints/hybrid/offline_stable_offline.pt`；离线预训练在所有实验中 **只来自同一个训练 seed**。
- 每个变体运行 **3 个在线训练随机种子：42、43、44**，每个在线交互预算为 **10,000 步**。
- 评估节点：0、2,000、4,000、6,000、8,000、10,000 online training environment steps。
- 每个策略在 **同一组 50 个固定 reset seed** 上进行 deterministic evaluation；训练中的诊断评估与训练交互单独计数。
- 表格数值为 **3 个在线训练种子的评估 Return 均值**；置信区间（CI）在在线种子层面计算，**不能等同于多个独立离线预训练种子的算法显著性**。
- `baseline` 在 A/B/C 中重复，用于确保比较的基准设置一致，不应把三次相同配置重复统计为 9 个独立实验种子。

### 3. 代码结构与依赖

```text
configs/stage41_pendulum.yaml     # Stage4.1 基准与消融默认设置
utils/ablation_schedule.py       # 离线比例/BC 权重/学习率调度
scripts/run_stage41.py           # 自动生成 8 个配置，按在线种子训练
scripts/evaluate_stage41.py      # 相同 reset seed 评估、在线种子聚合与配对比较
scripts/plot_stage41.py          # Return 曲线图
tests/test_stage41.py             # 配置/数值/端到端测试
docs/stage41_ablations.md         # 详细实现说明
```

先安装依赖并检查模型：

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q tests/test_hybrid.py tests/test_stage41.py
Test-Path checkpoints/hybrid/offline_stable_offline.pt
```

最后一行必须返回 `True`。`data/pendulum/train.npz` 和 `val.npz` 需要按 Stage3 流程事先生成；不要使用 `test.npz` 更新任何网络。

### 4. 三组消融的可复现命令

#### 实验 A：在线 BC 约束

对照 `baseline`（线性退火 BC）、`bc_fixed`（固定 BC 权重）、`bc_off`（在线关闭 BC）。

```powershell
python scripts/run_stage41.py --families bc --seeds 42,43,44 --online-steps 10000 --eval-every 2000 --eval-episodes 10 --output-root runs/stage41_bc --checkpoint-root checkpoints/stage41_bc
python scripts/evaluate_stage41.py --manifest runs/stage41_bc/manifest.json --episodes 50 --steps 0,2000,4000,6000,8000,10000 --output-root runs/stage41_bc/evaluation
python scripts/plot_stage41.py --csv runs/stage41_bc/evaluation/aggregate_curves.csv --output runs/stage41_bc/evaluation/learning_curves.png
```

#### 实验 B：离线重放采样比例

对照 `baseline`（0.75→0.20 线性下降）、固定比例 `ratio_025`、`ratio_050`、`ratio_075`。

```powershell
python scripts/run_stage41.py --families ratio --seeds 42,43,44 --online-steps 10000 --eval-every 2000 --eval-episodes 10 --output-root runs/stage41_ratio --checkpoint-root checkpoints/stage41_ratio
python scripts/evaluate_stage41.py --manifest runs/stage41_ratio/manifest.json --episodes 50 --steps 0,2000,4000,6000,8000,10000 --output-root runs/stage41_ratio/evaluation
```

#### 实验 C：在线学习率

对照 `baseline`、`lr_half`（0.5×）、`lr_fifth`（0.2×）。学习率缩放同时作用于在线 Actor、Critic、Alpha 优化器；以配置的 base LR 为基准，避免对已有优化器 LR 反复乘系数。

```powershell
python scripts/run_stage41.py --families lr --seeds 42,43,44 --online-steps 10000 --eval-every 2000 --eval-episodes 10 --output-root runs/stage41_lr --checkpoint-root checkpoints/stage41_lr
python scripts/evaluate_stage41.py --manifest runs/stage41_lr/manifest.json --episodes 50 --steps 0,2000,4000,6000,8000,10000 --output-root runs/stage41_lr/evaluation
```

### 5. 实测结果（2026-10-09）

下面是已完成 A/B/C 的评估文件报告均值，**不是推测结果**。

#### 实验 A：BC 约束（平均 Episode Return）

| 在线步数 | baseline | bc_fixed | bc_off |
| ---: | ---: | ---: | ---: |
| 0 | -139.01 | -139.01 | -139.01 |
| 2,000 | -1074.00 | -1008.10 | **-475.20** |
| 4,000 | -370.37 | -466.67 | **-142.38** |
| 6,000 | -138.87 | -214.32 | -138.95 |
| 8,000 | -145.89 | **-139.22** | -142.04 |
| 10,000 | **-139.89** | -144.60 | -140.20 |

`bc_off` 在 4,000 步时基本恢复离线初始水平，但它在 2,000 步仍有明显退化；10,000 步时没有确定的最终性能优势。

#### 实验 B：离线数据占比（平均 Episode Return）

| 在线步数 | baseline | ratio_025 | ratio_050 | ratio_075 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | -139.01 | -139.01 | -139.01 | -139.01 |
| 2,000 | -1074.00 | -1003.91 | -990.57 | **-984.40** |
| 4,000 | -370.37 | -591.72 | -328.20 | **-302.70** |
| 6,000 | **-138.87** | -261.48 | -141.60 | -139.69 |
| 8,000 | -145.89 | -144.65 | **-138.00** | -139.73 |
| 10,000 | -139.89 | -143.35 | **-138.10** | -141.93 |

25% 离线数据方案的恢复较慢。50% 和 75% 在当前设置下中期表现较好，但全部方案依然出现了严重的早期性能下降。

#### 实验 C：在线学习率（平均 Episode Return）

| 在线步数 | baseline | lr_half | lr_fifth |
| ---: | ---: | ---: | ---: |
| 0 | -139.01 | -139.01 | -139.01 |
| 2,000 | **-1074.00** | -1091.73 | -1158.94 |
| 4,000 | **-370.37** | -422.77 | -729.17 |
| 6,000 | **-138.87** | -140.71 | -407.48 |
| 8,000 | -145.89 | **-145.13** | -149.97 |
| 10,000 | **-139.89** | -145.29 | -145.82 |

只降低学习率并未防止早期策略退化；0.2× 学习率在该实验中恢复明显更慢。

### 6. 核心发现与局限

1. **共同现象：** 原始 Offline 平均 Return 约 `-139`，三类消融中的在线 baseline 在 2,000 步退化至约 `-1074`，后期恢复；因此应报告整个微调过程，不应只报告最终 Return。
2. **BC 对恢复速度有影响：** `bc_off` 在 4,000 步已接近原始 Offline 水平，但不能归因为“BC 是退化的唯一原因”。
3. **样本比例影响恢复路径：** 固定 25% 离线数据的恢复相对慢，而 50%/75% 的中期表现有所改善。
4. **学习率缩放不是充分修复：** 简单降低全优化器学习率未改善前 2,000 步的崩溃。
5. **最终结果：** 10,000 步时各变体 Return 大多在 -138 到 -146 附近，没有可信的最终收益结论。
6. **统计限制：** 同一个离线 checkpoint、三个在线随机种子；样本少，CI 宽，且存在多配置/多检查点的比较选择风险。无法证明某个消融对其他任务具有普适优势。
7. **训练/评估 Return 不同：** 本阶段图表来自各 checkpoint 的 deterministic evaluation；不代表训练交互过程中的真实累计回报。

### 7. 数据产物与下一步

```text
runs/stage41_bc/evaluation/
runs/stage41_ratio/evaluation/
runs/stage41_lr/evaluation/
  episode_returns.csv
  per_seed_curves.csv
  aggregate_curves.csv
  paired_vs_baseline.csv
  evaluation_summary.json
```

运行产生的 `checkpoints/`、`runs/`、`data/` 依旧建议留在本地，**不要提交模型权重或大型训练数据到 GitHub**；如需共享科学结果，可导出精简统计表至 `docs/`。

**Stage4.1 已完成预定 A/B/C 单因素实验**；下一步为 Stage4.2 早期退化原因诊断，优先检查 Actor 相对 Offline 策略的动作偏移、Q 估计与 TD 代理误差、SAC 温度，以及在线样本混合比例。Stage4.2 的代码和结论须在新的阶段分支独立维护。



---

## Stage 4.2：早期策略退化诊断（正式实验已完成）

**实验完成日期：2026-10-09。** 五个变体 × 三个在线训练随机种子，总计 15 次、每次 10,000 步在线训练。五个变体：`baseline`、`q_norm`、`critic_delay`、`actor_anchor`、`combined`。全程使用同一个离线预训练 checkpoint，评估按相同的 50 个环境 reset seeds 进行。

- [完整实验报告：`docs/stage42_results.md`](docs/stage42_results.md)
- [机制与代码说明：`docs/stage42_diagnostics.md`](docs/stage42_diagnostics.md)
- [正式实验评估曲线](docs/assets/stage42_return_curves.png)
- [全部聚合曲线 CSV](docs/results/stage42_aggregate_curves.csv)

### 关键结果

| 方案 | 0 | 100 | 500 | 1,000 | 2,000 | 4,000 | 10,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | -139.01 | -1150.81 | -1279.35 | -1314.85 | -996.82 | -337.77 | -138.12 |
| `q_norm` | -139.01 | -138.95 | -139.17 | -153.42 | -143.04 | -145.60 | -137.19 |
| `critic_delay` | -139.01 | -139.01 | -139.01 | -1099.02 | -1246.75 | -301.76 | -145.48 |
| `actor_anchor` | -139.01 | -371.74 | -363.82 | -449.29 | -792.70 | -553.70 | -136.21 |
| `combined` | -139.01 | -139.01 | -139.01 | -140.01 | -145.31 | -139.55 | -137.58 |

![Stage4.2 正式实验 Return 曲线](docs/assets/stage42_return_curves.png)

**核心发现：** `baseline` 在前 500 步由初始 Return 约 `-139.01` 退化至 `-1279.35`，而 `q_norm` 约为 `-139.17`，`combined` 约为 `-139.01`。在 2,000 步时，`q_norm` 和 `combined` 也基本保持原始性能。`critic_delay` 只推迟了退化；`actor_anchor` 有一定保护作用，但不如 Q Norm 稳定。10,000 步时各方案最终性能接近，**暂不能声称最终策略具有显著收益**。

### 真实在线训练 Return

| 变体 | 前 2,000 步训练 Episode 平均 Return | 前 2,000 步严重失败率 | 全程训练 Episode 平均 Return |
|---|---:|---:|---:|
| `baseline` | -1196.61 | 73.3% | -425.37 |
| `q_norm` | -164.39 | 3.3% | -169.58 |
| `critic_delay` | -936.15 | 56.7% | -407.75 |
| `actor_anchor` | -492.92 | 36.7% | -357.18 |
| `combined` | -163.40 | 6.7% | -170.94 |

相比原始基线，`q_norm` 不仅在确定性评估中更稳定，在线训练时实际采集的 episode Return 也明显改善；在 500 步时，其 Actor 动作漂移 MSE 为 `0.0143`，Baseline 为 `0.4032`。TD 代理误差并未在所有情况下更低，因而不能将这一改进直接解释为 Critic 全面更准确。

### 复现命令

```bash
python -m pytest -q tests/test_hybrid.py tests/test_stage41.py tests/test_stage42.py
# 安装专门的 slurm/ 脚本后，可在 Slurm 集群一键提交 15 组实验
bash slurm/stage42_submit.sh
# 或者复评已有 checkpoint
python scripts/evaluate_stage41.py \
  --manifest runs/stage42_slurm/manifest.json \
  --episodes 50 --steps 0,100,250,500,1000,2000,4000,6000,8000,10000 \
  --output-root runs/stage42_slurm/evaluation
```

**统计边界：** 只有 3 个在线随机种子，使用单一共享离线预训练 checkpoint，且仅验证 `Pendulum-v1`；初期策略稳定性的改善不能自动推论为跨环境算法优势。关于 Alpha 下降、真实训练回报、机制诊断与未来 Stage5 的方向，请参阅[完整结果报告](docs/stage42_results.md)。
