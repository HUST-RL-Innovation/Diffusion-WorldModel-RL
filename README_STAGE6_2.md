# Stage6.2 — Action-Gradient Reliability Diagnostics

**性质：只诊断，不训练新模型，不改变 Stage5—6.1 源码及 checkpoint。**

## 科研问题

在 Pendulum-v1 上，世界模型的一步预测 MSE 很低时，通过世界模型求得的动作收益梯度，是否仍会导致错误动作选择？模型不确定性、参考策略动作距离、一步预测误差，分别能否识别这种错误？

Stage5.1 的加权 Imagine 梯度远小于 BC 梯度，Stage6.1 的在线改进未被证实；因此本阶段**不把梯度校准直接当成已经有用的新算法**。先识别错误是否存在，再判断是否值得开发门控机制。

## 输出文件和解释

每个种子输出独立目录，例如 `runs/stage62/diagnostic_s43/`：

- `gradient_probes.csv`：对固定 validation 状态上的 SAC 与 DDPM 行为动作，计算世界模型动作梯度、去不确定性惩罚的梯度、仅奖励项梯度和 SAC Q 梯度；使用仿真中心/边界差分估计短期与长期参考梯度；报告错误动作更新的预测收益与真实收益。
- `candidate_ranking.csv`：同一组 K 个 DDPM 候选在无约束筛选与 trust radius 限制下的预测与真实结果。候选 0 作为基准；`oracle_regret_h` 是受约束集合内的实际最佳动作相对模型所选动作的后悔值。
- `summary.json`：错误方向、**一步 MSE 最低四分位中的错误梯度方向率**、平均梯度误差、候选回退/改进、简单风险指标的 AUROC。对于标签只有一个类别的指标，AUROC 为 `null`，不虚报有效判断结果。
- `metadata.json`：训练 seed、配置、验证集采样下标和 checkpoint、数据 SHA-256，以便复现。

注意：`true_h` 是**从同一 Pendulum 物理状态克隆起点开始**，首步执行测试动作，其余 H−1 步执行冻结 SAC Actor，累计真实仿真奖励，然后**使用与模型一致的 SAC Critic 终端自举**。因此对比 `model_full` 和 `true_h`，可相对隔离世界模型的 rollout 与惩罚偏差，**不能据此证明 Critic 正确**。

`true_long` 采用相同首步动作、后续冻结 SAC 策略，累计 `long_horizon` 步模拟奖励，**不使用 Critic bootstrap**。它更接近实际回报，但与 H 步模型分数不是同一目标函数，差异可能包含后续价值估计误差。

`one_step_next_mse` 和 `one_step_reward_sqerr` 需要使用真实仿真输出，只能作为**特权研究诊断变量**，不能直接用在没有真实反馈的部署决策算法中。当前模拟器克隆忽略了原轨迹已经经过的回合步数（离线 `[cos,sin,omega]` 不包含这项）；每次比较都从新建的时间窗口开始，在相同窗口内比较才公平。

## 兼容范围与限制

- **仅支持 `Pendulum-v1`** 和其 3 维 `[cosθ,sinθ,θ_dot]` 观测、1 维动作。不能直接拿来克隆 MuJoCo/Reacher 状态。
- 读取 **已有 Stage5 各 seed 世界模型和扩散策略 + Stage4 冻结 SAC Teacher**。当前 Stage5 replicas seeds 43/44/45 共用 SAC Teacher 和离线数据，所以结果不代表三次完全独立的数据采样实验。
- 使用 `data/pendulum/val.npz` 作机制诊断；不要用保留的最终 test 集调校阈值。
- 世界模型梯度使用 Stage5 `imagined_value`，包括 uncertainty penalty 和终端 Q，另列无 penalty / reward-only / Q-only 分解。
- `gradient_step` 是一个受动作边界约束的**诊断动作扰动**，不是任何网络的训练更新。
- 默认 `sign_threshold=0.05`：真实有限差分梯度绝对值低于此值视为方向不明确，不硬判对错。
- **初版只评估候选动作的信号可靠性，不实现学习式校准器或 online adaptation。** 如果多任务中不存在相应错误，就不应盲目扩张完整算法。

## 代码安装（本地与服务器）

ZIP 解压到项目根目录后，文件将位于：

```
models/stage62/__init__.py
models/stage62/core.py
models/stage62/pendulum_oracle.py
scripts/stage62_probe.py
scripts/stage62_aggregate.py
configs/stage62_probe_s43.yaml
configs/stage62_probe_s44.yaml
configs/stage62_probe_s45.yaml
slurm/stage62_probe_l40.sbatch
tests/test_stage62.py
README_STAGE6_2.md
```

不修改或覆盖 Stage5/6/6.1 代码。先执行：

```bash
cd ~/workspace/Diffusion-WorldModel-RL
conda activate rl_stage42
python -m pytest -q tests/test_stage62.py
```

可在登录节点做**CPU smoke test**（不训练网络）：

```bash
python scripts/stage62_probe.py \
  --config configs/stage62_probe_s43.yaml \
  --device cpu --smoke
```

输出到 `runs/stage62/smoke/s43/`，**禁止覆盖**；如果已执行过，请先查看结果，无须重跑；再次执行相同 smoke 命令会拒绝覆盖。要重复 smoke，请先将旧目录归档备份，不要直接删掉科研数据。

正式实验前确认路径：

```bash
for s in 43 44 45; do
  ls -lh checkpoints/stage5/replicas/$s/world_ensemble.pt \
         checkpoints/stage5/replicas/$s/diffusion_rl.pt
done
ls -lh checkpoints/hybrid/offline_stable_offline.pt data/pendulum/val.npz
```

可以用独立输出目录比较 Stage5 与 Stage6.1 更新后的世界模型（**不必训练新模型**）。例如：

```bash
python scripts/stage62_probe.py \
  --config configs/stage62_probe_s43.yaml \
  --world-checkpoint checkpoints/stage61/world_diffusion/s43/world_model.pt \
  --output-dir runs/stage62/online_world_s43 \
  --device cpu
```

**上述是路径示例**：请先用 `ls` 检查 Stage6.1 实际 checkpoint 路径；Stage6.1 保存的世界模型需要与 Stage5 ensemble checkpoint 格式兼容。不要覆盖原 `diagnostic_s43` 的结果。也可以用 `--finite-difference-step 0.04 --output-dir runs/stage62/fd004_s43` 做数值敏感性试验。

正式在 hepnode0 登录节点提交：

```bash
mkdir -p logs
sbatch slurm/stage62_probe_l40.sbatch
```

完成 3 个数组任务后：

```bash
python scripts/stage62_aggregate.py
```

汇总位于 `runs/stage62/analysis/aggregate.csv`、`per_seed.csv`，重复运行会拒绝覆盖。

## 解释和下一阶段门槛

值得继续研发校准算法的情形是：多个 seed/任务有可重复的模型动作方向错误，这些错误与真实选择退化相关，且其风险**不能被普通不确定性、动作偏移或单纯减小扰动所充分解释**。否则应该暂停此方向，改做 Stage6.1 的模块更新许可消融。

### 方法学风险

- 动力学可微梯度 vs 有限差分参考：误差依赖 `finite_difference_step`，应复核至少两个步长，尤其是在动作饱和或长期不连续轨迹附近。
- 单步模型预测正确不能推出多步策略后果可信。
- 长时域真实 rollout 采用冻结 SAC，并非在线真实采集，也不代表未知行为策略的价值。
- AUC 在样本过少、类别不平衡时不稳定；不要把 diagnostic AUC 当泛化结论。
- 消融候选筛选的 `true_h` 包含冻结 SAC Critic，因此无法作为完整现实绩效的唯一依据；必须同时看 `true_long`。
- 不声称泛化到其他物理环境、CCF 论文新颖性或已提高 Return。
