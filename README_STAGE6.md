# Stage6 — Offline-to-Online World-Model Diffusion RL

> 中文运行与研究说明，基于已归档的 Stage5 / Stage5.1。**不是 DreamerV3、Dreamer 4 或 RSSM 的实现。**

## 目标与代码边界

本阶段以 Stage5.1 Full 模型为离线起点，建立如下闭环：

1. **离线加载**：加载 Stage5 的 SAC、五成员观测空间世界模型，以及对应 seed 的 Diffusion RL checkpoint。
2. **可选离线训练**：在固定 `train.npz` 上对 Diffusion 做指定次数的强化学习目标热启动更新（默认 200 次）。这一阶段无新环境交互。
3. **在线采集**：根据 Diffusion（或可选的 SAC/WM 规划策略）在真实 Gymnasium 环境中执行动作，并准确计数新增 transitions。
4. **在线微调**：离线/在线混合 Replay 供 SAC 辅助 Actor-Critic、世界模型和 Diffusion Policy 更新。
5. **评测**：使用此前未用于 Stage5/5.1 调参的 `80000..80099` 环境初始种子，对比离线/在线 SAC、Diffusion、WM+Diffusion Planner。
6. **结果追踪**：输出配置来源、输入文件 SHA256、在线采样数量、训练 CSV、独立 component checkpoint 和诊断用快照。

模型仍为**观测空间 Residual Ensemble**。没有潜空间重构、RSSM、模型联合 Actor-Critic 梯度更新，也不保证算法超过 SAC。在线 Critic 的 TD 目标来自更新中的 SAC Actor，而不是 Diffusion Actor，所以**这是一套可运行的混合在线训练原型，不是一个完全独立的 Diffusion Actor-Critic 新算法**。

### 梯度链路

- SAC 辅助模型在线更新其 Actor/双 Q/Target Q/alpha。
- Diffusion 更新时冻结 SAC 和世界模型参数，但保持 `Q(s,a)` 和想象回报对动作的梯度；用冻结权重产生目标梯度更新 Diffusion。
- 世界模型每隔若干真实交互步，从混合 Replay 中做 bootstrap 更新；保持 Stage5 离线归一化统计量冻结，避免在线阶段重新标定模型输出造成分布跳变。
- 单纯用世界模型想象生成的 transition **不计为真实交互样本**，本实现的 Replay 仅存放真实 Gym 环境返回的数据。

## 新增文件

```text
models/stage6/__init__.py
models/stage6/core.py
scripts/stage6_train.py
scripts/stage6_eval.py
scripts/stage6_aggregate.py
configs/stage6_pendulum_s{43,44,45}.yaml
slurm/stage6_train_l40.sbatch
slurm/stage6_eval_l40.sbatch
tests/test_stage6.py
README_STAGE6.md
```

所有新增代码文件独立放置，不修改 Stage5/5.1 旧实现，不覆盖旧 checkpoints、runs、logs。

## 安装与新分支

建议先确认远程 `stage5.1-ablations` 代码与本地上传文件一致，且没有运行中的旧 Slurm 任务；如果你本地还有未提交修改，不要直接切换分支。

```bash
cd ~/workspace/Diffusion-WorldModel-RL
git branch --show-current
git status --short
git fetch origin
# 确认 Stage5.1 已提交、工作树无实质冲突后：
git switch -c stage6-offline-online
# 将 Stage6_Offline_Online_Patch.zip 上传项目根目录
unzip -n Stage6_Offline_Online_Patch.zip -d .
conda activate rl_stage42
python -m pytest -q tests/test_stage6.py
```

远程服务器通常有 Python：`/home/hlx/.local/miniconda/envs/rl_stage42/bin/python`。真实 GPU 正式训练必须通过 Slurm 在 L40 节点运行，不在登录节点直接训练。

## 前置 checkpoint 与数据

每个 seed（43/44/45）须存在：

```text
data/pendulum/train.npz
data/pendulum/val.npz
checkpoints/hybrid/offline_stable_offline.pt
checkpoints/stage5/replicas/<seed>/world_ensemble.pt
checkpoints/stage5/replicas/<seed>/diffusion_rl.pt
```

配置还保留 `checkpoints/diffusion_pendulum.pt` 作为历史记录，但本阶段加载的是对应 Stage5.1 Full 的 `diffusion.checkpoint`，**不是从原始 BC 权重重新训练**。

> `data/pendulum/train.npz` 由过去的 SAC 策略收集，因此这是共享的离线教师数据。报告必须区分**新增在线交互预算**与**产生预训练数据的历史交互成本**，不能宣称 0 数据成本。

## 先做隔离 smoke

预检 YAML 文件的路径存在后，在已有 GPU Slurm 交互环境运行：

```bash
python scripts/stage6_train.py --config configs/stage6_pendulum_s43.yaml --device cuda --smoke
```

`--smoke` 会在独立的 `runs/stage6_smoke/s43/` 和 `checkpoints/stage6_smoke/s43/` 下进行 2 次离线更新、12 次在线交互，不覆盖正式结果。重复相同 smoke 需换一个干净实验目录，而不是强行覆盖。

## 正式训练与评估

**务必在调用 sbatch 之前创建 logs 目录**（SBATCH output 是由 Slurm 在脚本执行前打开的）。

```bash
cd ~/workspace/Diffusion-WorldModel-RL
mkdir -p logs
TRAIN_JOB=$(sbatch --parsable slurm/stage6_train_l40.sbatch)
echo "$TRAIN_JOB"
# 训练都成功后才执行所有 3 个 seed 的评估
sbatch --dependency=afterok:${TRAIN_JOB} slurm/stage6_eval_l40.sbatch
```

默认单卡 L40、作业数组 43/44/45、一次最多一个任务；**脚本不包含 `#SBATCH --mem`**。

**注意：** 当 `sbatch --parsable` 返回如 `12345;clustername` 形式时，应先提取主作业编号再用于 `--dependency`，避免不同 Slurm 配置下格式问题。

默认 Stage6 每 seed：200 次离线 Diffusion 热启动更新 + 2000 次新增在线 environment steps；每环境步采 1 次 transition，采够最少 32 条在线样本后混合 SAC 与 Diffusion 更新；每 50 步做一组世界模型更新。混合离线样本比例为 75%（世界模型 50%）。可以通过 YAML 更改预算，但必须在训练前固定，并将实验版本记录清楚。

## 输出说明

```text
runs/stage6/s43/
  input_provenance.json
  updates.csv
  episodes.csv
  summary.json
  training_state.pt
  snapshots/envstep_*.pt
  evaluation/evaluation_episodes.csv
  evaluation/evaluation_summary.json
checkpoints/stage6/s43/
  sac_online.pt
  world_online.pt
  diffusion_online.pt
```

`training_state.pt` 保留了优化器与 Replay 内容，用于后续开发恢复训练功能；**本版本尚未提供可靠的跨进程精确恢复训练命令**，因为完整 Gym 环境状态与 episode 中途位置并未保存。为避免掩盖问题，训练重复运行会拒绝已有输出目录，而不是悄悄覆盖。

### 验证与归档

```bash
python scripts/stage6_aggregate.py
```

会创建 `runs/stage6/analysis/` 下的 `per_seed.csv`, `paired_per_seed.csv`, `aggregate.csv`；按**训练 seed** 汇总，不把 300 次相同环境种子评估当成 300 个独立训练。

## 实验设计注意事项

1. 最终评估种子 80000–80099 **预留为一次性 holdout**；调参应另外定义 dev evaluation，不得用这些最终种子选择超参数。
2. 离线基线阶段原 SAC/BC/world 权重由固定数据共同提供，不是三个全流程独立重训的 SAC。
3. `terminated` 进入 SAC bootstrap mask，`truncated`（时间上限）不计为终止；混淆二者会导致价值偏差。
4. 当前默认 `collection_policy: diffusion`，故 SAC 在线模型也在学习 Diffusion 采集的轨迹。为了与从 SAC 自主探索的在线训练公平比较，需要单独以 `collection_policy: sac` 运行等预算实验，不能把此处 `sac_online` 当作独立标准 SAC 在线基线。
5. 仅支持**与提供的 checkpoint 观测/动作维度兼容**的环境；更换为 Hopper/Walker2d 需要重新获取对应的数据、SAC、世界模型、Diffusion checkpoint。
6. 真实世界模型可能在在线数据上变差：`evaluation` 默认验证更新后世界模型的固定离线 val MSE 是否仍满足配置门限，失败时会拒绝使用 Planner；必要的 `--allow-unsafe-model` 仅用于明确标注的不安全诊断。
7. 新旧模型与在线训练后的 SAC 动作分布不同，世界模型/价值学习可能出现目标漂移；需要在后续研究里专门分析。

## 后续未完成工作

- 保存并恢复通用 Gym 环境的精确状态、训练中途恢复及 Slurm 自动重排队；
- RSSM / DreamerV3 潜空间世界模型 Actor-Critic；
- 仅 Critic 更新、不更新 SAC Actor 的对照；独立 SAC 在线基线；
- 第二个复杂连续控制任务与完整同预算 sample efficiency 曲线；
- 更严格的多种子、模型泛化与 OOD 机制评估。

**不得将此实验原型宣称为已经完成完整在线 DreamerV3 或严格 SOTA。**
