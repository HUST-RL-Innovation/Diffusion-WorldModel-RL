# Diffusion-WorldModel-RL

HUST-CS 大创项目：基于世界模型的扩散式强化学习算法研究。

这个仓库现在先按“教学型最小闭环”组织：不用一上来安装 MuJoCo/D4RL，也能先跑通一个连续控制 toy 任务，理解离线数据、世界模型、扩散动作生成和评估之间的关系。等流程熟了，再把 `envs/` 和数据集部分替换成 Gymnasium/MuJoCo/D4RL。

## 你应该怎么入手

1. 先把 Python 和 PyTorch 环境装好。

```bash
conda create -n wm_diffusion python=3.10 -y
conda activate wm_diffusion
pip install -r requirements.txt
```

如果你有 NVIDIA 显卡，建议先按 PyTorch 官网安装匹配 CUDA 的版本，再执行 `pip install -r requirements.txt`。

2. 先跑环境和最小模型检查。

```bash
python test_env.py
python scripts/train_world_model.py --steps 300
python scripts/train_policy.py --steps 300
python scripts/evaluate.py --episodes 5
```

3. 学习顺序建议：

- 第 1 周：看懂 `envs/register.py` 和 `envs/wrapper.py`，理解“状态、动作、奖励、下一状态”。
- 第 2 周：看懂 `models/world_model/rssm.py`，先把世界模型理解成“预测下一状态和奖励的神经网络”。
- 第 3 周：看懂 `models/diffusion/gaussian_diffusion.py`，先把扩散模型理解成“从噪声一步步还原动作”的生成模型。
- 第 4 周：把 toy 环境换成 Gymnasium 的简单连续控制任务，例如 `Pendulum-v1`。
- 之后再读 Dreamer、Diffusion Policy、Diffuser 等论文，把当前的教学代码逐步替换成更完整的研究实现。

## 当前目录

```text
configs/                 超参数配置
envs/                    toy 环境、环境创建、离线数据采集
models/world_model/      世界模型基础实现
models/diffusion/        扩散动作生成策略
scripts/                 训练与评估入口
utils/                   配置、日志、归一化等工具
data/                    本地数据，不提交到 git
checkpoints/             训练权重，不提交到 git
```

## 当前实现边界

这不是最终论文级算法，而是给团队起步用的可运行原型：

- 世界模型先使用确定性 latent dynamics，不是真正完整 Dreamer RSSM。
- 扩散策略先做行为克隆式动作生成，再逐步接入世界模型想象轨迹和强化学习目标。
- toy 环境用于学习工程流程，正式实验需要换成统一的连续控制 benchmark。

## 下一阶段：固定数据集与可信评测闭环

先固定一次离线数据，并按完整 episode 划分 train/val/test：

```bash
python scripts/collect_dataset.py
```

然后分别训练世界模型、MLP 行为克隆基线和 Diffusion BC：

```bash
python scripts/train_world_model.py
python scripts/evaluate_world_model.py
python scripts/train_mlp_bc.py
python scripts/train_policy.py
```

最后在相同环境 reset seed 下比较 Random / Heuristic / MLP BC / Diffusion BC：

```bash
python scripts/evaluate_policy.py --episodes 50
```

当前阶段仍是教学/实验基础设施阶段：`models/world_model/rssm.py` 是确定性 latent dynamics，`train_policy.py` 是 Diffusion Behavior Cloning。完成这一闭环后，再进入 SAC、offline RL、真正 RSSM 和 world-model imagined rollout 驱动的 diffusion RL。
