# Diffusion-WorldModel-RL

> **对应 Git 分支：`stage3-continuous-control`。** 本 README 记录截至 Stage 3 的完整工程与已完成实验；后续 Stage3.5 诊断和 Stage4 混合训练不属于本分支。

HUST-CS 大创项目：**基于世界模型的扩散式强化学习算法研究**。

当前仓库按逐阶段方式推进：

- **Stage 1**：toy 环境最小闭环，理解 `(s, a, r, s')`、世界模型与 Diffusion BC。
- **Stage 2**：固定离线数据集、按 episode 划分 train/val/test、加入 MLP BC、world-model 多步 rollout 评测与统一策略评估。
- **Stage 3**：接入 Gymnasium `Pendulum-v1`，重构连续动作环境接口，实现完整 SAC baseline，并用训练好的 SAC 采集 Pendulum 离线数据，再训练 World Model / MLP BC / Diffusion BC。

> 当前 world model 仍是 **deterministic latent dynamics**，不是完整 Dreamer RSSM；当前 diffusion policy 仍是 **Diffusion Behavior Cloning**，不是 Diffusion-QL。Stage 3 的重点是把真正的连续控制 RL 和标准 Gymnasium 工程链打通。

## 1. 环境安装

推荐 Python 3.10：

```bash
conda create -n rl_env python=3.10 -y
conda activate rl_env
pip install -r requirements.txt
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

## 8. 当前研究边界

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

下一步再进入：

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


## 9. Stage 3 已完成实验记录（Pendulum-v1）

> 本节是项目已运行的一次真实实验记录，结果依赖已训练 checkpoint、固定数据集与评估种子，不应被当作所有训练种子下的期望表现。所有策略在 `Pendulum-v1` 中的 Return **越高（越接近 0）越好**。

### 9.1 SAC 在线强化学习

已完成 50,000 环境交互步的 SAC 训练，其中保存了训练过程评估表现最佳的 checkpoint（约 35,000 步）及最终 checkpoint（50,000 步）。

独立 50-episode 对比中：

| Checkpoint | Mean Return | 备注 |
| --- | ---: | --- |
| `sac_pendulum.pt` | 约 -141.12 | 35k 时的 best |
| `sac_pendulum_last.pt` | 约 -152.19 | 50k 时的 last |

在该次配对测试中，best 对 50 个相同的初始化 seed 均优于 last，因此使用 **best checkpoint** 采集离线数据。上表与下一节统一策略评估使用的具体 seed 范围未必相同，不应直接将两组均值逐项当作同一次配对比较。

### 9.2 固定 SAC 离线数据

执行 `configs/dataset_pendulum.yaml` 后得到：

| 划分 | Episodes | Transitions |
| --- | ---: | ---: |
| Train | 140 | 28,000 |
| Validation | 30 | 6,000 |
| Test | 30 | 6,000 |
| **Total** | **200** | **40,000** |

数据来自 **stochastic SAC**（`deterministic: false`）并额外设置 `action_noise_std: 0.10`，因此不是无噪声确定性专家演示。此次数据的 episode 主要因 200-step 时间限制结束，不能将 timeout 直接视为物理意义的 terminal。

### 9.3 Pendulum World Model 的多步评估

对 `data/pendulum/test.npz`：

```text
test one-step next_obs MSE: 0.00006042
test one-step reward MSE:   0.00014670
```

| Rollout Horizon | Open-loop next observation MSE |
| ---: | ---: |
| 1 | 0.00006042 |
| 5 | 0.00276908 |
| 10 | 0.01251230 |
| 20 | 0.37353129 |
| 40 | 2.16376675 |
| 80 | 5.79139066 |

**观察：** One-step 预测误差很小，但较长开环预测发生明显误差累积，尤其从 10 到 20 步后增大。这里只包含 Stage 3 的总体预测误差；按状态维度、单位圆约束及具体轨迹的进一步诊断属于 Stage3.5 的工作，不应混入本分支代码说明。

### 9.4 MLP BC、Diffusion BC、SAC 策略对比

训练结果：

```text
Best validation MLP BC loss: 0.099357
Best validation Diffusion noise prediction loss: 0.476633
```

这两种 loss 的计算对象不同，不能直接比较数字大小。统一评估结果（50 个相同环境 reset seeds）：

| Policy | Mean Return | Std | Episodes |
| --- | ---: | ---: | ---: |
| Random | -1250.216 | 289.873 | 50 |
| Heuristic | -1222.091 | 208.632 | 50 |
| MLP BC | -159.156 | 85.598 | 50 |
| Diffusion BC | -481.614 | 269.232 | 50 |
| SAC | -152.480 | 81.317 | 50 |

**阶段性解释：** MLP BC 已能较好模仿 SAC 的行为；Diffusion BC 虽显著好于 Random，但仍弱于 MLP BC。此结果不表示“扩散策略天然低于 MLP”，而表示当前训练目标、低维动作和任务设置下尚未体现优势。

**关于 Heuristic：** 该策略在 Pendulum 上表现接近 Random，不应该将其视为正式专家基线。后续重点比较 SAC、MLP BC、Diffusion BC 及 Offline RL 方法。

## 10. 代码目录与研究状态说明

该分支相对 Stage 2 的主要新增项：

```text
configs/
├── sac_pendulum.yaml
├── dataset_pendulum.yaml
├── world_model_pendulum.yaml
├── mlp_bc_pendulum.yaml
└── diffusion_pendulum.yaml

models/sac/
├── networks.py          # Squashed Gaussian actor / Q networks
├── agent.py             # SAC Bellman targets / entropy / updates
└── checkpoint.py        # SAC checkpoint 管理

envs/
├── specs.py             # 观测维度/动作边界
└── policies.py          # 不同环境下的策略工具

utils/replay_buffer.py   # 在线经验池
scripts/train_sac.py
scripts/evaluate_sac.py
scripts/check_env.py
```

本分支已完成的是：SAC 在线训练、固定 SAC 离线数据、World Model、MLP BC、Diffusion BC 和统一评测。**尚未完成** TD3+BC、IQL、Diffusion-QL、完整 RSSM、离线—在线 Hybrid SAC，也尚未将 World Model 的想象数据用于优化扩散强化学习策略。

> Git 维护建议：若要在下一阶段继续研究，请从本分支另开分支；不要把后续 Stage3.5 / Stage4 的代码修改直接提交到 `stage3-continuous-control`，以保留阶段性可复现快照。训练权重、生成数据和大体积运行日志通常不应直接提交到 Git 仓库。
