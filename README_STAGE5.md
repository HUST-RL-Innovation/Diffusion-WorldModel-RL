# Stage5 — World Model + Q-guided Diffusion RL（增量版）

> 基于 Stage4.2 工程的独立增量实现；不覆盖 `README.md`、Stage4.2 代码及已训练 checkpoint。完整技术细节见 [docs/stage5_worldmodel_diffusion.md](docs/stage5_worldmodel_diffusion.md)。

## 核心内容

- **可训练的短时域世界模型集成**：基于真实 `train.npz` 的独立 bootstrap 成员，预测 `next_obs`、`reward` 及模型分歧度，按 `val.npz` 选取 checkpoint，并对 `test.npz` 检测开环滚动误差。
- **Q 引导的可微扩散策略**：从 Stage3 `Diffusion BC` 初始化，用可微 DDIM 动作采样对冻结 SAC 双 Q 网络求梯度，结合短时域世界模型想象回报、动作锚定与扩散去噪损失优化参数。
- **模型预测规划**：用世界模型为 SAC 或 Diffusion 候选动作打分，惩罚模型分歧度，执行最高分动作（MPC，每步重规划）。
- **统一评测**：八个对照策略在同一环境 reset seeds 下比较，严格区分 DDPM 与 DDIM 的采样器差异；保存 per-episode Return、配对差异、模型滚动误差和图表。

**范围说明**：这是离线训练 + 真实环境评测的第一版 Model-Based Diffusion RL 原型。世界模型不是 Dreamer RSSM；冻结的 SAC 双 Q 网络仍是学习信号来源；未包含在线梯度更新、模型不确定性校准或跨环境显著性结论。性能提升须由正式实验结果判定。

## Windows PowerShell 安装

在你的 **Stage4.2 最新项目副本**中执行（新分支仅在工作区干净时创建）：

```powershell
cd D:\code\Diffusion-WorldModel-RL
git status --short
git switch -c stage5-worldmodel-diffusion
Expand-Archive -LiteralPath "Stage5_WorldModel_DiffusionRL_Complete.zip" -DestinationPath . -Force
python -m pytest -q tests/test_hybrid.py tests/test_stage41.py tests/test_stage42.py tests/test_stage5.py
```

本 ZIP 的根目录直接是 `models/`、`scripts/`、`configs/`、`docs/` 等，**不要再嵌套创建一层项目目录**。

安装依赖：`python -m pip install -r requirements.txt`。CUDA 版 PyTorch 按已安装环境选择，不需要重复下载大模型 Torch。

## 先检查现有真实数据与 checkpoint

```powershell
Test-Path data/pendulum/train.npz
Test-Path data/pendulum/val.npz
Test-Path data/pendulum/test.npz
Test-Path checkpoints/hybrid/offline_stable_offline.pt
Test-Path checkpoints/diffusion_pendulum.pt
```

必须全部是 `True`。两个 checkpoint 分别是：已训练 SAC 双 Q 教师；**基于 obs 条件**且为 16 步的 Stage3 Diffusion BC 模型。训练/评测脚本会检查 shape/condition。若想用 Stage4.2 的 q_norm 模型作为教师，在 `configs/stage5_pendulum.yaml` 中把 `sac.checkpoint` 指向存在且已验证的具体 checkpoint 文件。

缺少 Diffusion BC 时先运行：

```powershell
python scripts/train_policy.py --config configs/diffusion_pendulum.yaml
```

## 无需真实训练文件的功能测试（不用于科研结论）

```powershell
python scripts/stage5_smoke.py
```

将创建随机 Toy 教师模型和随机初始 Diffusion BC、训练 3 步世界模型/2 步 Diffusion RL，并跑完八种评测策略。只用于确保脚本和 checkpoint 的输入输出能够贯通。

## 真正的 Pendulum 训练

先执行短跑，并检查诊断：

```powershell
python scripts/stage5_run.py --config configs/stage5_pendulum.yaml --device cpu --world-steps 30 --diffusion-steps 10 --eval-episodes 2
```

**短跑会覆盖配置所指向的 Stage5 模型 checkpoint**，且得到的模型并非正式结果。建议短跑先在配置副本里修改 `world_model.checkpoint`、`diffusion.checkpoint` 和 `output_dir`，以免后续短跑覆盖正式模型。

正式运行（训练 6000 次世界模型更新、4000 次扩散 RL 更新，50 个真实评测 episode/策略）：

```powershell
python scripts/stage5_run.py --config configs/stage5_pendulum.yaml --device cpu
```

GPU 可用时使用 `--device cuda`；正式运行可在远程 Slurm 中提交，示例见详细文档。

## 重要输出

```text
checkpoints/stage5/world_ensemble.pt          # 校验集最佳集成世界模型
checkpoints/stage5/diffusion_rl.pt             # 价值+模型引导的扩散策略
runs/stage5/world_model_training.csv          # 训练、验证损失
runs/stage5/diffusion_training.csv            # BC/Q/imagined/anchor 分量
runs/stage5/world_model_open_loop.csv         # 测试集多步滚动误差
runs/stage5/evaluation_episodes.csv           # 真环境逐 episode Return
runs/stage5/evaluation_summary.json           # 各基线统计
runs/stage5/paired_deltas.csv                 # 相对第一个基线（默认 SAC）的逐 seed 配对统计
runs/stage5/*.png                           # 曲线图
```

正式实验建议至少 3～5 个**独立训练种子**；统一控制训练交互预算、固定评测初始状态、选择与测试分离。当前实现不包含自动的多种子训练汇总。

## 多种子正式实验

```powershell
python scripts/stage5_multiseed.py --config configs/stage5_pendulum.yaml --seeds 42,43,44 --device cuda --dry-run
python scripts/stage5_multiseed.py --config configs/stage5_pendulum.yaml --seeds 42,43,44 --device cuda
```

此驱动对 Stage5 的 World Model/Diffusion 训练种子独立，SAC/BC 来源 checkpoint 共享。
