# Stage5 研究与实现说明：World Model + Diffusion RL

## 1. 与申报书及 Stage4.2 的关系

原申报书的核心是有限交互下的世界模型强化学习基线、扩散式策略、稳定耦合、典型失效诊断。本阶段**在已经验证的 SAC 与 Diffusion BC 基础上增加真实的、可微的 RL 目标与短时域模型规划**。Stage4.2 Q Norm 稳定性结果不能自动推广到新策略；Stage5 必须独立比较。

**明确研究边界**：

- 当前仍是状态向量环境 `Pendulum-v1`，不是图像式 Dreamer/PlaNet RSSM。
- 世界模型是基于 `(s,a)->(s',r)` 的残差动力学 ensemble，估计分歧，**不是严格的后验不确定性校准**。
- RL 策略使用冻结的 Stage4 SAC 双 Q 作为价值学习信号，critic 并非与 Diffusion actor 联合在线更新；`imagined_value` 可反向传播到扩散策略。
- 在线交互只用于评测。没有将真实环境评测样本用于训练，因此**不得声称已实现“在线微调的完整融合算法”**。

## 2. 目录结构

| 文件 | 功能 |
|---|---|
| `models/stage5/ensemble.py` | Bootstrap residual ensemble、归一化、世界模型分歧度 |
| `models/stage5/policy.py` | 可微 DDIM、短时域想象回报、Diffusion RL 联合目标 |
| `models/stage5/planner.py` | SAC/Diffusion 候选动作的 ensemble MPC 选优 |
| `scripts/stage5_train_model.py` | 独立成员训练、`val.npz` checkpoint 选择 |
| `scripts/stage5_train_diffusion.py` | 载入 Stage3 Diffusion BC + Stage4 SAC critic，用模型/Q 梯度微调扩散策略 |
| `scripts/stage5_diagnostics.py` | `test.npz` 的 1/2/5/10/20 步开环误差，真实记录动作重放 |
| `scripts/stage5_evaluate.py` | 八个对照，逐回合评测/配对差异 CSV |
| `scripts/stage5_plot.py` | 回报对照图、训练指标曲线 |
| `scripts/stage5_run.py` | 依次调用完整流程 |
| `scripts/stage5_smoke.py` | 不依赖 Pendulum checkpoint 的 Toy 联调，不得用作性能结论 |
| `configs/stage5_pendulum.yaml` | 正式训练参数 |
| `configs/stage5_toy_smoke.yaml` | 冒烟测试参数 |
| `tests/test_stage5.py` | 动作范围、梯度、冻结 critic/world、预测、规划测试 |

## 3. 关键公式与算法

### 3.1 世界模型

每个独立网络预测标准化状态残差和回报：

\[
(\widehat{\Delta s}_{t}^{(i)},\hat r_{t}^{(i)})=f_{\phi_i}(s_t,a_t),\quad
\hat s_{t+1}^{(i)}=s_t+\widehat{\Delta s}_{t}^{(i)}.
\]

对 ensemble 成员输出求均值，并利用成员间预测方差（按训练数据尺度归一化）构造**启发式模型分歧度** \(u(s,a)\)。每个成员独立随机重采样 mini-batch；仅使用训练数据拟合归一化参数，`val.npz` 选 checkpoint，`test.npz` 只做事后误差检测。

### 3.2 可微采样的扩散策略

Stage3 GaussianDiffusionPolicy 的 `sample` 是不追踪梯度的祖先 DDPM，因此**不能**对 Q 直接做反向传播。本阶段实现 `differentiable_ddim`，每步估计无噪声动作，并使用确定性 DDIM-eta=0 迭代，经过平滑 `tanh` 变换和动作边界缩放后得到可微动作 \(a_\theta(s,\epsilon)\)。

请区分祖先 DDPM 和确定性 DDIM 的策略差异：评估中提供 `diffusion_bc_ddpm`、`diffusion_bc_ddim`、`diffusion_rl_ddpm`、`diffusion_rl_ddim`，避免因采样器变化混淆 RL 提升。

### 3.3 短时域想象优化

第一步使用当前扩散策略动作，后续（\(t>0\)）使用**冻结 SAC 教师的确定性动作**。对于 \(H \leq 5\) 的短轨迹，得到：

\[
\widehat G_H = \sum_{t=0}^{H-1}\gamma^t [\hat r_t -\lambda_u u(s_t,a_t)]
+\gamma^H Q_{\text{SAC}}(\hat s_H,a_{\text{SAC}}(\hat s_H)).
\]

注意：这不是完整的长时域扩散轨迹优化，而是通过世界模型对**首个扩散动作**提供额外模型梯度；后续仍依赖 SAC 教师。

联合目标为：

\[
\mathcal L = \lambda_{BC}\mathcal L_{\epsilon}
- \lambda_Q\frac{\mathbb E Q_{\min}(s,a_\theta)}{\sigma_Q}
- \lambda_M\frac{\mathbb E \widehat G_H}{\sigma_G}
+ \lambda_A\, \mathbb E\left\|\frac{a_\theta-a_{SAC}}{\text{action_scale}}\right\|_2^2.
\]

其中 \(\sigma_Q,\sigma_G\) 是当前批次的 detached 标准差下限为 1，用于避免价值梯度尺度剧烈变化；不是标准 SAC 的熵温度 \(\alpha\)，也不应称为复现某一特定 Diffusion-QL 论文。

### 3.4 MPC 规划

在真实环境每一步，分别由 SAC+noise 或 Diffusion 生成 K 个合法候选动作；由 ensemble 滚动预测近未来回报和终端 SAC Q，选择最高价值的首动作执行，然后**根据真实下一状态重新规划**。与“只用 Diffusion actor”进行隔离对照。

## 4. 可运行命令

所有命令在项目根目录执行，且已经激活依赖完备的 Python 环境。

**快速检查：**

```bash
python -m pytest -q tests/test_stage5.py
python scripts/stage5_smoke.py
```

**分步正式训练：**

```bash
python scripts/stage5_train_model.py --config configs/stage5_pendulum.yaml --device cuda
python scripts/stage5_train_diffusion.py --config configs/stage5_pendulum.yaml --device cuda
python scripts/stage5_diagnostics.py --config configs/stage5_pendulum.yaml --device cuda
python scripts/stage5_evaluate.py --config configs/stage5_pendulum.yaml --device cuda --episodes 50
python scripts/stage5_plot.py --config configs/stage5_pendulum.yaml
```

没有 GPU 就改为 `--device cpu`；绘图脚本不需要 `--device` 参数。

也可以一步运行：

```bash
python scripts/stage5_run.py --config configs/stage5_pendulum.yaml --device cpu
```

**仅验证 checkpoint 接口时**，不要把默认正式路径改成 smoke 文件：

```bash
python scripts/stage5_smoke.py
```

**Slurm（在已有 GPU CUDA 环境的登录节点、项目根目录执行）：**

```bash
export PYTHON_BIN="$(which python)"
sbatch --export=ALL,PYTHON_BIN="$PYTHON_BIN" slurm/stage5_gpu.sbatch
# 或使用 CPU：
sbatch --export=ALL,PYTHON_BIN="$PYTHON_BIN" slurm/stage5_cpu.sbatch
```

在 `hepnode0` 中可用 `conda activate rl_stage42`（如果该环境已经包含项目依赖），再运行上述命令。Slurm 使用捕获到的**绝对 Python 路径**，避免 batch 作业的 Conda 激活失败。仅提交一份 CPU/GPU 任务，避免重复训练。

## 5. 严格对照与失败判定

| 策略标签 | 说明 |
|---|---|
| `sac` | 固定 Stage4 SAC 教师；原代码不动 |
| `diffusion_bc_ddpm` | 既有 Diffusion BC + 祖先采样 |
| `diffusion_bc_ddim` | 既有 Diffusion BC + 可微链（评估时无梯度） |
| `diffusion_rl_ddpm` | Stage5 RL 权重 + 祖先采样 |
| `diffusion_rl_ddim` | Stage5 RL 权重 + DDIM |
| `wm_sac` | ensemble 规划 SAC 动作候选；模型驱动 RL 基线 |
| `wm_diffusion_bc` | ensemble 规划初始 BC 候选（DDIM） |
| `wm_diffusion_rl` | ensemble 规划 RL Diffusion 候选（DDIM） |

统一 `evaluation.seed=30000` 的 reset seeds；记录逐 episode Return，同时将每个策略都用到的真实评测交互数量列入成本考虑。主要比较 `diffusion_bc_ddim` vs `diffusion_rl_ddim`、`wm_diffusion_bc` vs `wm_diffusion_rl`、`sac` vs `wm_sac`。若评估均值下降、模型误差过大或 RL 损失爆炸，则要如实标记为失败，而非默认声称增益。

- `world_model.max_val_next_obs_mse`、`max_val_reward_mse` 为**启发式规划门槛**；如果验证误差超标，评测拒绝运行含 `wm_` 的方案。`--allow-unsafe-model` 仅用于调试，应显式说明。
- 模型每一步不预测 termination，真实终止由环境决定。因此 horizon 先设 2，不宜在长想象轨迹上夸大可靠性。
- Q 网络冻结，会出现 Q 对分布外动作过度估计的风险。Anchor、BC 和不确定性惩罚只是缓解措施，不提供安全或泛化保证。
- 当前只支持平坦连续动作；若需要离散动作/图像/多机器人、多头动态规划，后续需要重构。
- `test.npz` 不能再参与选模与调参，验证数据使用 `val.npz`。
- 检查真实环境评测预算：`num_policies * episodes * horizon` 是评估的**上界**，并非零环境交互；只有**训练阶段**不使用新环境样本。

## 6. 论文/结题后续工作

1. 在单一环境做 3～5 个独立训练种子，并报告配对 95% CI；当前不提供自动多种子汇总。
2. 增加更复杂连续控制任务及对应的高质量离线数据，比较模型误差积累/时延。
3. 研究 ensemble 对分布外行为的分歧可靠性；需要做 uncertainty-error correlation 而不是直接把 disagreement 当校准置信区间。
4. 后续阶段再联合更新 world model、critic、diffusion actor，并加入**真实在线数据回流**；当前 Stage5 仍为冻结 critic 的离线模型驱动扩散策略原型。
5. 对照 Dreamer-style imagined actor-critic 或正规 offline diffusion RL baselines，确认是否优于具备完整机制的论文算法。

## 7. 注意事项

- 不覆盖 Stage4.2 的既有 `README.md`，推荐仅在其中追加链接 `[Stage5](README_STAGE5.md)`。
- 不包含 `data/*.npz` 和 `checkpoints/*.pt`，避免大文件及私有训练工件上传 GitHub。
- `.sbatch` 与 Bash 脚本请使用 LF 换行符；Windows Git 若出现大量 `^M`，参考 Stage4.2 曾遇到的问题做定向修复。
- 任何未经外部数据验证的 toy smoke 数字都不是研究成果。

## 8. 多训练种子重复实验

`stage5_multiseed.py` 可以对世界模型和 Diffusion RL 分别使用 42、43、44 等独立随机种子进行整套训练/评估，并将各个种子的 checkpoint 和结果存到不同目录，避免覆盖。上游 Stage4 SAC/Stage3 BC 仍是**共享的训练权重**。

```bash
python scripts/stage5_multiseed.py --config configs/stage5_pendulum.yaml --seeds 42,43,44 --device cuda --dry-run
python scripts/stage5_multiseed.py --config configs/stage5_pendulum.yaml --seeds 42,43,44 --device cuda
```

结果文件：`runs/stage5/seeds/per_seed_results.csv` 和 `aggregate_results.csv`。此汇总是跨 Stage5 世界模型/扩散策略训练随机种子的方差，不能替代对独立 SAC 教师训练种子的完整统计。
