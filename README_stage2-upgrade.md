# Diffusion-WorldModel-RL

**华中科技大学（HUST-CS）大学生创新训练项目：基于世界模型的扩散式强化学习算法研究**

> **本 README 对应 Git 分支：`stage2-upgrade`**  
> 当前阶段：**Stage 2 — 固定离线数据集与可信基线评估**  
> 后续的 Pendulum-v1 / SAC 属于 Stage 3，不包含在本分支的正式实现范围。

## 1. 项目简介与阶段目标

本仓库采用逐阶段研究与实现的方式：先通过简单连续控制 Toy 环境跑通可复现的实验闭环，再引入标准连续控制环境、在线和离线强化学习，最后探索世界模型与扩散策略的耦合。

- **Stage 1（保留）**：Toy 环境、基础 World Model、Diffusion Behavior Cloning（BC）与初步评估。
- **Stage 2（本分支）**：一次性采集并固定数据集；按完整 episode 划分训练、验证和测试数据；建立 MLP BC 与 Diffusion BC 基线；增加世界模型的多步开环预测误差评估；在相同重置种子下对比多个策略。
- **后续阶段（不在本分支）**：Gymnasium `Pendulum-v1`、SAC、真正的 Offline RL、world-model imagined rollout 与 Diffusion RL。

这一阶段主要回答三个基础问题：数据与评估是否可复现？简单 MLP 和 Diffusion 是否能够模仿行为策略？一步预测准确的世界模型在多步滚动时误差如何变化？

> **研究边界：** 当前世界模型使用 deterministic latent dynamics，并非完整 Dreamer/RSSM；当前扩散模型用于行为克隆，并未引入 Q-learning、价值引导或策略改进目标，因此不应称作完整 Diffusion RL。

## 2. 安装运行环境

建议使用 Python 3.10。仓库依赖见 `requirements.txt`：PyTorch、NumPy、PyYAML、tqdm、matplotlib。此阶段的 Toy 流程**不要求安装** MuJoCo / D4RL 或 Gymnasium。

```powershell
conda create -n rl_env python=3.10 -y
conda activate rl_env
python -m pip install -r requirements.txt
```

如果你已有能运行的 Conda 环境，可继续使用；若使用 NVIDIA GPU，应按 PyTorch 官方说明选择匹配的安装版本。

在项目根目录做最小检查：

```powershell
python test_env.py
```

## 3. Stage 2 核心改动

### 3.1 固定离线数据集

Toy 环境状态包含当前位置、速度和目标信息；动作是受限的连续控制量。本阶段在 `configs/dataset_config.yaml` 中配置：

```yaml
seed: 0
env:
  id: toy
  horizon: 80
  target: 1.0
  action_limit: 1.0
  process_noise: 0.005
data:
  num_episodes: 100
  policy: heuristic
  noise_scale: 0.25
  output_dir: data/toy
split:
  train_ratio: 0.70
  val_ratio: 0.15
```

数据采集时先生成完整轨迹，然后**按 episode 划分** train/val/test，避免同一条轨迹的不同 transition 同时出现在训练与测试集中。

```powershell
python scripts/collect_dataset.py --config configs/dataset_config.yaml
```

输出：

```text
data/toy/train.npz
data/toy/val.npz
data/toy/test.npz
```

`utils/dataset.py` 包含数据保存、加载、按 episode 划分及批量抽样的基础工具。采集后应固定数据，不要每训练一个模型就重新采集一次，以保证基线比较条件一致。

### 3.2 World Model：确定性潜在动力学

简化模型由 Encoder、latent dynamics、Decoder 和 reward predictor 构成，用于预测下一观测和奖励。

```text
observation s_t ──Encoder──> latent z_t
                                │
                           + action a_t
                                │
                          Dynamics MLP
                                │
                             latent z_t+1
                                ├──> Decoder ──> next observation
                                └──> Reward head
```

训练时使用固定 `train.npz`，以 `val.npz` 选择模型，最后仅在 `test.npz` 上报告性能。

### 3.3 MLP Behavior Cloning

增加简单 MLP 策略：给定状态直接回归行为数据中的动作，作为对照基线。它主要优化动作预测误差。

### 3.4 Diffusion Behavior Cloning

条件扩散网络通过反复去噪，从随机噪声生成连续动作。当前 denoiser 是适合低维动作的 Conditional MLP；训练目标为噪声预测误差，**并未进行基于奖励的强化学习优化**。

### 3.5 统一评估

使用相同的一组环境 reset seeds 对比：

```text
random / heuristic / mlp / diffusion
```

评估输出每个策略的 mean、std 和配对 episode 回报，使比较不依赖单个轨迹。

## 4. 完整复现步骤

推荐按下列顺序执行。首次运行时要先采集固定数据，然后训练三类模型，再评估。

**步骤 1 — 固定数据：**

```powershell
python scripts/collect_dataset.py --config configs/dataset_config.yaml
```

**步骤 2 — 训练 World Model：**

```powershell
python scripts/train_world_model.py --config configs/world_model_config.yaml
```

默认输出：`checkpoints/world_model.pt`。

**步骤 3 — 评估 World Model：**

```powershell
python scripts/evaluate_world_model.py --checkpoint checkpoints/world_model.pt --dataset data/toy/test.npz --horizons 1,5,10,20,40
```

输出：

```text
runs/world_model_rollout.csv
runs/world_model_rollout.png
```

**步骤 4 — 训练 MLP BC：**

```powershell
python scripts/train_mlp_bc.py --config configs/mlp_bc_config.yaml
```

默认输出：`checkpoints/mlp_bc.pt`。

**步骤 5 — 训练 Diffusion BC：**

```powershell
python scripts/train_policy.py --config configs/diffusion_config.yaml
```

默认输出：`checkpoints/diffusion_policy.pt`。

**步骤 6 — 统一比较：**

```powershell
python scripts/evaluate_policy.py --config configs/diffusion_config.yaml --episodes 50 --policies random,heuristic,mlp,diffusion
```

所有命令均从仓库根目录执行；训练 checkpoint 和数据文件需在评估前存在。

### 快速调试

不想第一次就运行完整训练时，可以先缩短更新步数：

```powershell
python scripts/train_world_model.py --steps 300
python scripts/train_mlp_bc.py --steps 300
python scripts/train_policy.py --steps 300
```

该短训练用于**检查代码链路**，不应当作正式实验结果。

## 5. 已完成的历史实验结果

以下数字是本项目在此前 Toy 环境的一次实际实验记录，旨在说明 Stage 2 已有的可复现实验类型；重新训练、数据种子或模型选择发生变化时，结果可能不同。

### 5.1 World Model

| 指标 | MSE |
| --- | ---: |
| One-step next observation | 0.00047754 |
| One-step reward | 0.00967902 |
| 5-step open-loop | 0.00110976 |
| 10-step open-loop | 0.00126684 |
| 20-step open-loop | 0.00155605 |
| 40-step open-loop | 0.00154692 |

在简化 Toy 任务中，多步误差没有出现特别严重的累积；这只是该环境上的结果，不代表更复杂动力学环境也会如此。

### 5.2 策略回报

50 个相同初始化种子的评估：

| 策略 | Mean Return | Std |
| --- | ---: | ---: |
| Random | -132.780 | 101.381 |
| Heuristic | -42.819 | 38.717 |
| MLP BC | -42.925 | 38.731 |
| Diffusion BC | -45.142 | 39.726 |

**阶段性解释：** MLP BC 和 Diffusion BC 都能学习 Toy 行为策略；但在这类低维、较简单任务中，Diffusion BC 没有显示出明显优于 MLP BC 的优势。

## 6. 关键工程目录

```text
configs/
├── dataset_config.yaml       # Toy 离线数据采集配置
├── world_model_config.yaml   # World Model 训练配置
├── mlp_bc_config.yaml        # MLP BC 配置
└── diffusion_config.yaml     # Diffusion BC 配置

envs/                         # Toy 环境与数据采集
models/
├── world_model/              # 确定性 latent dynamics World Model
├── behavior_cloning/         # MLP BC
└── diffusion/                # Conditional MLP denoiser / diffusion

scripts/
├── collect_dataset.py
├── train_world_model.py
├── evaluate_world_model.py
├── train_mlp_bc.py
├── train_policy.py
└── evaluate_policy.py

utils/                         # 数据集、配置、日志等

data/                         # 运行时生成，不建议提交 Git
checkpoints/                  # 训练权重，不建议提交 Git
runs/                         # 实验结果与图表
```

## 7. 实验注意事项与后续方向

- train/val/test 的 episode 必须相互独立；test 不参与 checkpoint 选择或调参。
- MLP BC 的 action MSE 与 Diffusion BC 的 noise-prediction loss 不是同一指标，不能直接比较数值大小；应以统一环境 Return 和动作误差等共同评估。
- 仅用 Toy 环境验证代码流程，不足以支持复杂连续控制或论文级结论。
- 下一阶段应该接入标准连续控制任务和真正在线 RL baseline，检验 World Model 的长期预测误差及 Diffusion BC 在更真实控制任务上的表现。

**推荐后续分支：** `stage3-continuous-control`；Stage 3 的运行方法应查看该分支的 README，而非在 Stage 2 运行 Stage 3 新脚本。
