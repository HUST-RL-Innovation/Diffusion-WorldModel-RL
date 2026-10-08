# Diffusion-WorldModel-RL

HUST-CS 大创项目：**基于世界模型的扩散式强化学习算法研究**。

当前仓库按逐阶段方式推进：

- **Stage 1**：toy 环境最小闭环，理解 `(s, a, r, s')`、世界模型与 Diffusion BC。
- **Stage 2**：固定离线数据集、按 episode 划分 train/val/test、加入 MLP BC、world-model 多步 rollout 评测与统一策略评估。
- **Stage 3**：接入 Gymnasium `Pendulum-v1`，重构连续动作环境接口，实现完整 SAC baseline，并用训练好的 SAC 采集 Pendulum 离线数据，再训练 World Model / MLP BC / Diffusion BC。
- **Stage 3.5**：诊断 World Model 多步预测误差、物理约束偏离与 Diffusion BC 动作采样分散问题。
- **Stage 4**：构建离线预训练、在线混合微调、纯在线对照三模式统一训练框架。

> **当前阶段：Stage 4（离线—在线混合强化学习框架）。** 既有 world model 仍为 **deterministic latent dynamics**，并非完整 Dreamer RSSM；diffusion policy 仍为 **Diffusion Behavior Cloning**，并非 Diffusion-QL。Stage4 目前是基于 SAC 的离线—在线混合训练基线，还没有完成 World Model + Diffusion RL 的最终融合。

**阶段导航**：[环境安装](#1-环境安装) · [Stage 3 SAC](#4-stage-3apendulum-v1--sac) · [Stage 3.5 诊断](#stage-35-diagnostics-before-offline-rl) · [Stage 4 混合训练](#stage-4离线在线混合的强化学习算法框架)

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


### Stage4 首版实验状态与已知问题

该分支保留的是混合 SAC 的**第一版基线实现**，用于验证固定离线训练数据、在线经验混合采样、训练交互预算统计与统一评测的完整流程。实际在 Pendulum-v1 的首次完整纯离线实验中出现明显退化：

| 指标 | 首版纯离线实验 |
| --- | ---: |
| BC warmup 后的训练 loss | 约 0.03 |
| 最终 held-out action MSE | 1.713541 |
| 离线训练后评估 Return（10 episodes） | -1306.844 |

训练后期 Actor 偏离数据行为，控制效果接近随机。根据源码分析，Actor 直接使用未经归一化的 Q 优化项、固定的 BC 权重，以及缺少离线最佳 checkpoint 恢复机制，可能共同造成退化；这些是故障假设而不是唯一已证实原因。

> **请勿将此分支中的首版算法表现描述为有效的 Offline RL 性能结论。** 修复版请使用 [`stage4-offline-stability-fix`](https://github.com/MrZhou-1234/Diffusion-WorldModel-RL/tree/stage4-offline-stability-fix) 分支，其 README 与 `docs/offline_divergence_fix.md` 提供更完整的训练稳定性改进和实验结果。

### 后续研究路线

- Stage4.1：在线离线数据采样比例、BC 约束、学习率消融；
- 后续离线强化学习基线：TD3+BC、IQL、Diffusion-QL；
- 再探索 World Model imagined rollout 与 Diffusion RL 的融合和误差控制。

以上均为后续计划，不表示已在当前分支完成。
