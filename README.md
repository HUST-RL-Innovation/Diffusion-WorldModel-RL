# Diffusion-WorldModel-RL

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

## Stage 4.1：离线—在线混合强化学习消融实验

在 Stage4 完成离线预训练、在线微调和统一评测的基础上，
Stage4.1 重点研究混合训练过程中的策略稳定性及样本利用效率。

### 主要功能

1. 离线数据采样比例消融：25%、50%、75%
2. 在线 BC 约束消融：固定、线性衰减、关闭
3. 在线学习率消融：原始、0.5 倍、0.2 倍
4. 支持多训练随机种子
5. 支持复用已训练的 Offline checkpoint
6. 支持分阶段保存模型与统一评测
7. 自动生成实验统计与学习曲线

### 运行测试

python -m pytest -q tests/test_hybrid.py tests/test_stage41.py

### 快速实验

python scripts/run_stage41.py --families bc --seeds 42 --online-steps 1000 --eval-every 500 --eval-episodes 2 --output-root runs/stage41_smoke --checkpoint-root checkpoints/stage41_smoke

### 正式实验

python scripts/run_stage41.py --families ratio,bc,lr --seeds 42,43,44 --online-steps 10000 --eval-every 2000 --eval-episodes 10 --output-root runs/stage41_full --checkpoint-root checkpoints/stage41_full

### 统一评测

python scripts/evaluate_stage41.py --manifest runs/stage41_full/manifest.json --episodes 50 --steps 0,2000,4000,6000,8000,10000 --output-root runs/stage41_full/evaluation

### 绘制曲线

python scripts/plot_stage41.py --csv runs/stage41_full/evaluation/aggregate_curves.csv --output runs/stage41_full/evaluation/learning_curves.png

### 实验目标

研究离线数据采样比例、在线行为克隆约束及学习率
对在线微调稳定性、最终策略性能和样本效率的影响。

当前阶段属于算法消融与实验分析，
不代表已经验证某种配置具有显著性能优势。