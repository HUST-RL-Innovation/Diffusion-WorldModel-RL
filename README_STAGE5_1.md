# Stage 5.1 — Diffusion RL 损失消融与想象回报梯度诊断

> 项目：**Diffusion-WorldModel-RL — 基于世界模型的扩散式强化学习算法研究**
> 所在分支：`stage5.1-ablations`（预期分支，具体以 `git branch --show-current` 为准）
> 环境：`Pendulum-v1`
> 阶段：**Stage 5.1 已完成主要消融、终点梯度诊断及训练轨迹补充实验**；后续方法改进尚未在本阶段完成。
> 本文数据来自已保存的 Stage5.1 CSV 及其补充实验，不包含新的训练结果。

## 1. 本阶段研究目标

Stage 5 已实现以下核心模块：

1. **世界模型**：五成员 Bootstrap Residual Dynamics Ensemble，在观测空间预测下一状态和奖励，并用模型间分歧度构造不确定性代理指标。
2. **扩散策略**：从预训练 Diffusion Behavior Cloning (BC) 权重初始化，使用与执行路径对齐的可微 DDPM 动作采样。
3. **强化学习引导**：利用冻结 SAC Critic 的 Q 值、世界模型的短时想象回报及 SAC Actor Anchor 优化 Diffusion Policy。
4. **推理时保守规划**：`K=4` 个候选动作、预测时域 `H=2`、`world_full` 排序，采用以初始 Diffusion 动作为中心、半径 `δ=1.0` 的 Trust Region。

Stage 5.1 旨在检验 **Q 引导与世界模型想象回报的独立贡献**，并解释为什么移除这些训练项后策略 Return 变化不大。

本阶段包含三个相互关联但评估用途不同的实验：

| 实验 | 主要问题 | 数据来源 |
|---|---|---|
| **A. 训练损失消融** | Q 与 Imagine 分别是否有稳定收益？ | `runs/stage51/analysis/` |
| **B. 最终策略梯度诊断** | 不同损失的实际加权梯度有多大、方向是否相近？ | `runs/stage51/diagnostics/gradient/analysis/` |
| **C. 训练轨迹 + 终端 Q 消融** | 梯度现象是否贯穿训练？去掉 Imagine 终端 Critic 是否改善回报？ | `runs/stage51_supplement/analysis_complete/` |

## 2. 方法与损失函数

Full 配置的策略损失为

$$
\mathcal{L} = \lambda_{BC}\mathcal{L}_{BC} + \lambda_Q\mathcal{L}_Q
+ \lambda_I\mathcal{L}_{Imagine} + \lambda_A\mathcal{L}_{Anchor},
$$

其中 `λ_BC=1.0`、`λ_Q=0.25`、`λ_I=0.10`、`λ_A=0.5`。直接 Q 损失通过固定 Critic 对 DDPM 生成动作求值；Anchor 约束 Diffusion 动作偏离固定 SAC Actor。Q 与 Imagine 的回报项分别以其当前批次、`detach()` 后的标准差（最小为 1）归一化，再取负号实现最大化。

长度为 `H=2` 的想象回报采用：

$$
\widehat{G}_{H} =
\sum_{t=0}^{H-1}\gamma^t\bigl(\hat r_t-\lambda_u u_t\bigr)
+ \beta\gamma^{H}\min\{Q_1(\hat s_H,a_H), Q_2(\hat s_H,a_H)\},
$$

- `γ=0.99`，`λ_u=1.0`；`u_t` 是世界模型集成分歧度；`β` 是终端 Critic bootstrap 系数。
- 第一个动作由可微 DDPM 产生；后续动作与终端动作由冻结的 SAC Actor 给出。
- 原始 Full 实验为 `β=1`；后续 `no_terminal_q` 实验设为 `β=0`。
- 这里的 Imagine 是**短时观测空间模型预测**，并非 Dreamer/RSSM 的潜空间想象训练。

### 2.1 主消融矩阵（实验 A）

| Variant | `q_weight` | `imagined_weight` | 训练来源 |
|---|---:|---:|---|
| `full` | 0.25 | 0.10 | 复用已完成的 Stage5 Full checkpoint |
| `no_q` | 0 | 0.10 | 从同一 Diffusion BC 初始化重新训练 |
| `no_imagine` | 0.25 | 0 | 从同一 Diffusion BC 初始化重新训练 |
| `neither` | 0 | 0 | 从同一 Diffusion BC 初始化重新训练 |

**重要区别：**

- `no_q` 只关掉**显式 Q loss**，其 Imagine 目标仍可能使用冻结 SAC Critic 的终端 Q。
- `neither` 仍保留 **BC + SAC Actor Anchor**，不是纯 BC。
- `no_imagine` 关闭的是**训练时**的 Imagine loss；推理时仍可使用世界模型规划。
- 四组保持相同数据、训练预算、规划配置和环境评估种子；每组训练种子为 `43/44/45`。

### 2.2 补充消融矩阵（实验 C）

| Variant | `q_weight` | `imagined_weight` | `bootstrap_weight` | 说明 |
|---|---:|---:|---:|---|
| `full_retrain` | 0.25 | 0.10 | 1.0 | Full 匹配条件下重新训练 |
| `no_terminal_q` | 0.25 | 0.10 | 0.0 | 删除 Imagine 的终端 SAC Q，仅保留模型短期奖励和不确定性惩罚 |
| `no_imagine_control` | 0.25 | 0 | 1.0（无实际影响） | No-Imagine 匹配复训对照 |

各组均训练 4000 次更新、共享早期 SAC/BC 教师来源，世界模型按训练种子复用 Stage5 已训练权重。

## 3. 训练设置与公平比较边界

| 项目 | 设置 |
|---|---|
| 环境 | `Pendulum-v1`（观测 3 维、动作 1 维） |
| 数据 | `data/pendulum/train.npz`、`val.npz`、`test.npz` |
| 训练种子 | 43、44、45 |
| SAC Critic/Actor | `checkpoints/hybrid/offline_stable_offline.pt`，冻结 |
| Diffusion BC 初始化 | `checkpoints/diffusion_pendulum.pt` |
| 世界模型 | `checkpoints/stage5/replicas/{seed}/world_ensemble.pt` |
| Diffusion 更新 | 4000 steps；batch 128；学习率 `1e-4` |
| Diffusion 生成 | DDPM 16 steps |
| 规划配置 | `K=4`、`H=2`、`world_full`、`trust_radius=1.0` |
| 实验 A 环境评估 | reset seeds `60000–60099`，每训练种子 100 episodes |
| 实验 C 环境评估 | reset seeds `70000–70099`，每训练种子 100 episodes |
| 验证集梯度诊断 | `val.npz`，不更新任何参数 |

三个 Stage5 训练种子 **共享固定离线数据、预训练 SAC 教师与 BC 初始化**，仅重训对应 Stage5 世界模型和 Diffusion 策略组件；因此它们不等于三次全流程独立复现实验。不同训练种子使用相同环境 reset seeds，是有意为之的配对设计，**300 episodes 不等于 300 个独立训练样本**。

## 4. 实验结果

### 4.1 主消融结果：60000–60099（实验 A）

下表为三个训练种子的 episode 平均 Return 再取均值。**Pendulum Return 越接近 0 越好**。

| Variant | Diffusion RL | WM + Trust Planner |
|---|---:|---:|
| `full` | -264.43 | **-218.72** |
| `no_q` | **-260.17** | -221.85 |
| `no_imagine` | -266.27 | -223.06 |
| `neither` | -264.69 | -219.65 |
| SAC（共享基线） | -143.28 | 不适用 |
| Diffusion BC（共享基线） | -393.22 | 不适用 |

相对于 `full` 的 WM + Trust Planner：

| 比较 | 平均 Return 差（消融 − Full） | 95% CI（跨 3 个训练种子，t 区间） |
|---|---:|---|
| `no_q` | -3.13 | [-23.99, +17.73] |
| `no_imagine` | -4.34 | [-31.00, +22.32] |
| `neither` | -0.93 | [-30.93, +29.07] |

**观察：** Full 的保守规划比原始 Diffusion RL 平均高约 `45.72` Return，但仍低于 SAC 约 `75.44`；删除 Q/Imagine 并未造成稳定且明确的性能下降。由于只有三个训练种子，区间较宽，不能从“不显著”推导出“效果完全等价”。

### 4.2 最终 checkpoint 梯度诊断（实验 B）

三个 Full 训练种子的验证批次梯度统计：

| 指标 | 均值 |
|---|---:|
| 加权 BC 梯度 L2 范数 | 2.65560 |
| 加权 Q 梯度 L2 范数 | 0.03778 |
| 加权 Imagine 梯度 L2 范数 | 0.00774 |
| 加权 Anchor 梯度 L2 范数 | 0.30826 |
| `cos(grad_Q, grad_Imagine)` | **+0.7794** |
| `cos(grad_Q, grad_ModelOnly)` | **-0.4893** |
| 终端 Q 绝对贡献的代理比例 | 96.39% |
| DDPM 最终动作裁剪元素比例 | 2.34% |

加权 Imagine 梯度范数仅约为 BC 的 `0.29%`；Q 为 BC 的 `1.42%`。完整 Imagine 与 Q 梯度明显同向，而移除终端 Critic 后的纯模型 Imagine 梯度与 Q 反向。

**注意：** 这是最终 checkpoint 附近、指定验证批次的**局部梯度**，不是所有训练更新中实际参数增量的因果分解；终端 Q 的绝对占比亦非梯度贡献占比。

### 4.3 全训练过程梯度轨迹（实验 C）

在训练步数 `0、50、100、250、500、1000、2000、3000、4000` 保存模型快照，再使用固定验证数据与随机性进行配对探针。

`full_retrain` 在上述 9 个时间点、三个训练种子的汇总均值：

| 指标 | 均值 |
|---|---:|
| 加权 BC 梯度范数 | 3.19363 |
| 加权 Q 梯度范数 | 0.03593 |
| 加权 Imagine 梯度范数 | 0.00623 |
| 加权 Anchor 梯度范数 | 0.34887 |
| `cos(grad_Q, grad_Imagine)` | **+0.7021** |
| `cos(grad_Q, grad_ModelOnly)` | **-0.6231** |

这些采样点显示：**额外引导项的加权梯度相对 BC 持续较弱**；完整 Imagine 通常与 Q 同向，去掉终端 Q 则与 Q 反向。快照无法代表连续全部 4000 步的逐步梯度。

### 4.4 终端 Q 消融 Return：70000–70099（实验 C）

| Variant | Diffusion RL | WM + Trust Planner |
|---|---:|---:|
| `full_retrain` | -286.44 | -235.52 |
| `no_terminal_q` | -285.96 | -230.84 |
| `no_imagine_control` | **-285.55** | **-229.31** |

相对 Full 复训，`no_terminal_q` 的 WM + Trust Return 平均差为 `+4.68`（95% CI 约 `[-20.86, +30.23]`），`no_imagine_control` 为 `+6.21`（95% CI 约 `[-13.79, +26.22]`）。区间均跨 0，**没有证据证明去掉终端 Q 能稳定提高真实 Return**。

**实验 A 和实验 C 的评估种子不同，应分别分析，不应将两批 Return 的均值变化解释为同条件训练进步或退化。**

## 5. 科研结论与当前边界

### 可以得出的结论

1. 在当前 `Pendulum-v1`、固定预训练教师与三训练种子条件下，Full 的 Q/Imagine 两个训练项未表现出明确、稳定的独立 Return 收益。
2. 对已诊断的验证批次及训练快照，加权 BC 梯度范数显著大于 Q/Imagine 梯度范数，说明当前训练存在**梯度尺度不均衡**的现象。
3. 完整 Imagine 在数值和梯度方向上均明显受到终端 SAC Critic 影响；纯模型短期回报可产生不同方向的信号，但没有经 Return 证明其带来独立优势。
4. Stage5 的保守规划组合在当前任务改善了无约束规划的退化，但仍未超过 SAC。

### 不应声称的结论

- **不能声称世界模型或 Q 函数不重要**：`no_q` 仍有 Imagine terminal Q；`no_imagine` 评估时仍可使用世界模型规划。
- **不能声称已找到新颖的通用算法理论**：梯度重叠、模型误差利用、行为约束与价值优化的冲突均有既有相关研究。
- **不能声称超过 SAC 或实现在线 RL**：本阶段主要是固定离线数据训练，真实环境只用于评估。
- **不能声称实现完整潜空间世界模型**：当前为观测空间的 Ensemble dynamics，并非 RSSM / Dreamer 类结构。
- **不能声称跨环境/OOD 泛化**：至今仅在 Pendulum 中完成系统性 Stage5.1 实验。

**阶段定位：** Stage5.1 的主要成果是完成可复现的训练损失消融与梯度机制诊断，为后续选择有新颖性的研究问题提供证据，而不是在该阶段已经提出并验证了一种新的 SOTA 方法。

## 6. 代码与实验文件索引

主要程序如下（请以实际仓库当前文件为准）：

```text
models/stage5/
  ensemble.py                         # 观测空间世界模型集成
  policy.py                           # DDPM / Q / Imagine / Anchor 损失
  planner.py                          # 候选动作排序与 Trust Region

scripts/
  stage51_make_configs.py             # 创建/核对原 12 组 YAML
  stage51_run.py                      # 原始损失消融训练/评估入口
  stage51_diagnostics.py              # 行为与动作诊断
  stage51_aggregate.py                # 实验 A 返回值汇总
  stage51_gradient_probe.py           # 实验 B：最终权重梯度探针
  stage51_gradient_aggregate.py       # 实验 B 汇总
  stage51_supp_config.py              # 实验 C 配置核对
  stage51_supp_train.py               # 实验 C 匹配重训 + 中间快照
  stage51_supp_probe.py               # 实验 C：训练轨迹梯度探针
  stage51_supp_eval.py                # 实验 C：新留出种子评估
  stage51_supp_aggregate.py           # 实验 C 汇总

configs/
  stage51_{full,no_q,no_imagine,neither}_s{43,44,45}.yaml
  stage51_supp_{full_retrain,no_terminal_q,no_imagine_control}_s{43,44,45}.yaml

slurm/
  stage51_train_l40.sbatch
  stage51_eval_l40.sbatch
  stage51_gradient_l40.sbatch
  stage51_supp_train_l40.sbatch
  stage51_supp_probe_l40.sbatch
  stage51_supp_eval_l40.sbatch

tests/
  test_stage51_ablations.py
  test_stage51_gradient_probe.py
  test_stage51_supplement.py
```

### 6.1 结果与权重位置

```text
checkpoints/stage5/replicas/{seed}/diffusion_rl.pt               # 实验 A Full 原权重（只读）
checkpoints/stage51/{variant}/s{seed}/diffusion_rl.pt            # 实验 A 新权重
checkpoints/stage51_supplement/{variant}/s{seed}/diffusion_rl.pt # 实验 C 最终权重
checkpoints/stage51_supplement/{variant}/s{seed}/snapshots/     # 实验 C 中间快照

runs/stage51/{variant}/s{seed}/                                  # 实验 A 逐训练种子日志和评估
runs/stage51/analysis/                                          # 实验 A 汇总
runs/stage51/diagnostics/gradient/analysis/                     # 实验 B 汇总
runs/stage51_supplement/{variant}/s{seed}/                       # 实验 C 训练日志和评估
runs/stage51_supplement/gradient_probes/                         # 实验 C 梯度轨迹
runs/stage51_supplement/analysis_gradients_only/                 # 实验 C 仅梯度汇总
runs/stage51_supplement/analysis_complete/                       # 实验 C 完整汇总
logs/                                                            # Slurm .out/.err（若已配置）
```

如 Git 忽略 `runs/` 和 `checkpoints/`，GitHub **不会**包含本次实验的完整结果或模型权重。需另行备份 CSV/JSON、最终权重、必要快照、Slurm 日志及版本信息，以便复现和结题。

## 7. 环境与复现命令

### 7.1 环境

在远程登录节点（提交 Slurm，勿直接在登录节点跑正式 GPU 训练）：

```bash
cd ~/workspace/Diffusion-WorldModel-RL
conda activate rl_stage42
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
git branch --show-current
git rev-parse HEAD
```

项目原有依赖以 `requirements.txt` 和所在环境实际安装版本为准。每次正式实验应保存具体 Git commit、配置快照、数据/模型输入 SHA256、Slurm Job ID。

### 7.2 代码核查和测试（不会重训）

```bash
python scripts/stage51_make_configs.py --check
python scripts/stage51_supp_config.py --check
python -m pytest -q \
  tests/test_stage51_ablations.py \
  tests/test_stage51_gradient_probe.py \
  tests/test_stage51_supplement.py
```

### 7.3 从全新、干净输出目录复现实验时使用的 Slurm 命令

**注意：本仓库目前已有正式实验产物；脚本通常采用“存在即拒绝覆盖”的保护。不要在旧目录直接重跑并删除结果，更不要为了重跑而执行 `git reset --hard` 或 `rm -rf`。以下命令仅供配置齐全且输出目录为空的新复现实验使用。**

```bash
# 实验 A：原始消融（9 个新增训练 + 12 组评估）
TRAIN=$(sbatch --parsable slurm/stage51_train_l40.sbatch)
sbatch --dependency=afterok:${TRAIN} slurm/stage51_eval_l40.sbatch

# 实验 B：现有最终权重的梯度诊断（12 个阵列任务）
sbatch slurm/stage51_gradient_l40.sbatch

# 实验 C：9 组匹配复训 + 快照梯度诊断 + 新留出评估
SUPP_TRAIN=$(sbatch --parsable slurm/stage51_supp_train_l40.sbatch)
sbatch --dependency=afterok:${SUPP_TRAIN} slurm/stage51_supp_probe_l40.sbatch
sbatch --dependency=afterok:${SUPP_TRAIN} slurm/stage51_supp_eval_l40.sbatch
```

原有 Slurm 脚本不应包含 `#SBATCH --mem`。建议按实际集群设置日志输出，例如 `#SBATCH --output=logs/%x-%A_%a.out` 与 `#SBATCH --error=logs/%x-%A_%a.err`；提交前应先创建 `logs/`。修改 Slurm 路径不会自动移动已有日志。

### 7.4 汇总脚本（若目标汇总目录已经存在，应先查看已有结果）

```bash
python scripts/stage51_aggregate.py
python scripts/stage51_gradient_aggregate.py
python scripts/stage51_supp_aggregate.py --gradients-only
python scripts/stage51_supp_aggregate.py
```

**提醒：** 这些汇总程序对同名输出存在覆盖保护，已完成实验无需重复生成；应直接读取原 CSV。以下路径对应本阶段关键汇总：

```text
runs/stage51/analysis/aggregate.csv
runs/stage51/analysis/paired_vs_full.csv
runs/stage51/diagnostics/gradient/analysis/gradient_by_variant.csv
runs/stage51_supplement/analysis_complete/gradient_by_variant_step.csv
runs/stage51_supplement/analysis_complete/return_by_variant.csv
runs/stage51_supplement/analysis_complete/paired_vs_full.csv
```

## 8. 后续方向（不属于 Stage5.1 已完成功能）

1. **独立贡献验证**：在相同候选动作和约束下，对比 `Q-only`、`World-only`、`World+Q` 规划，避免把 Trust Region 的收益全部归因于世界模型。
2. **机制归因**：进一步区分世界模型动力学误差、Critic 价值高估及策略分布偏移对规划失败的贡献。
3. **更有代表性的任务**：增加第二连续控制环境、不同离线数据质量与 OOD 测试。
4. **申报书目标补全**：有限在线微调、潜空间世界模型基线与实际推理延迟测量。
5. **创新性评估**：围绕明确且未被已有工作充分解决的研究问题提出方法，并与相关强基线公平比较；上述问题诊断本身不代表新算法贡献。

## 9. 版本管理建议

本 README 可直接置于仓库**根目录**，文件名为 `README_STAGE5_1.md`，也可在根目录 `README.md` 中添加：

```markdown
- [Stage5.1：损失消融与梯度诊断](README_STAGE5_1.md)
```

Windows PowerShell 中仅提交该文档的示例：

```powershell
cd D:\code\Diffusion-WorldModel-RL
git branch --show-current
git status --short
git add README_STAGE5_1.md
git diff --cached --check
git commit -m "docs: document Stage5.1 ablations and diagnostics"
git push -u origin stage5.1-ablations
```

如需同时提交其他新增代码，请**先检查 `git status --short` 并选择性 `git add`**；不要把 `logs/`、`runs/`、`checkpoints/`、原始权重或临时文件误提交。若远程分支有新提交，应先安全同步再推送。

---

**结果解释原则：** 以原始 per-seed / per-episode CSV、训练日志及模型来源记录为准；汇总均值不替代随机种子级统计。本文描述的是 **Stage5.1 在当前固定 Pendulum 任务上的可复现结论**，不代表方法已优于 SAC、可跨任务泛化或已实现完整在线世界模型强化学习。
