# Stage6.1 — Offline-to-Online Stability Fix / 保守在线微调与模块消融

> 基于 Stage5.1 + Stage6 的 **增量代码**；不覆盖 `scripts/stage6_*`、`configs/stage6_*`、`runs/stage6/` 或 `checkpoints/stage6/`。
>
> 这是具有模块隔离、冻结教师和保守在线更新的**工程研究基线**，不是 Dreamer/RSSM，也不预先保证会超过 SAC。

## 1. 出发点与问题

在原 Stage6 Pendulum-v1 的 3 个种子上，在线微调后 SAC Return 从约 -143 降至约 -1705，Diffusion 和 WM+Planner 也下降。日志显示在线 SAC 价值估值漂移、Diffusion 与动态 SAC Actor 的动作偏差增大。原 Stage6 还把 Stage5 预训练 Diffusion 作为 `diffusion_offline`，而在线前有额外离线热启动，因此不能将所有差值归因于在线训练。

Stage6.1 用**冻结参考、低频保守更新、阶段 checkpoint + 独立开发集评估**来做机制隔离。对 SAC 使用项目现有的 `HybridSACAgent.update_hybrid`（Stage4 CQL-inspired 正则，不是严格复现标准 CQL），不触碰 Stage6 原版。

## 2. 四组消融

| 变体 | 离线热启动（200 diffusion updates） | 在线 SAC | 在线世界模型 | 在线 Diffusion | 新增环境交互 |
|---|---|---|---|---|---|
| `frozen` | 是 | 否 | 否 | 否 | 2000 |
| `diffusion_only` | 是 | 否 | 否 | 是 | 2000 |
| `world_diffusion` | 是 | 否 | 是 | 是 | 2000 |
| `conservative_full` | 是 | 是，保守正则 | 是 | 是 | 2000 |

所有变体默认使用固定的 Stage5 Diffusion 行为策略来**收集真实模拟环境数据**（`collection_policy: frozen_diffusion`），并隔离采集的随机数流。这保证对比时环境数据尽可能一致，重点辨识模块更新带来的差异；由于行为策略不随训练改变，本轮研究的是**在线采集的新经验驱动微调**，不是完整的自适应采样/主动探索闭环。若改成 `diffusion`，会构成适应性采样，但不同组采集数据分布也随之不同，不适合作为主要模块归因实验。

## 3. 设计要点

- 冻结 **原始 SAC teacher** 和 **原始 Diffusion policy**，用于固定 Q/Imagination 指导、策略参考，阻止在线 Critic 漂移影响 Diffusion 损失目标。
- 可训练的 SAC 单独用 `HybridSACAgent` 初始化；Actor/Critic/Alpha LR 分开指定，不继承 Stage5 checkpoint 里较高的原始优化器学习率。
- SAC 使用行为克隆 BC、CQL-inspired 惩罚、冻结参考 Actor 锚定；默认更新间隔为每 4 个真实环境步（不是每步更新）。
- Diffusion 用原始可微 DDPM Q/Imagination 目标 + BC + 固定 SAC Actor anchor；额外使用共享 DDIM 随机噪声计算对**原始 Diffusion** 的动作偏差正则。默认每 2 个真实环境步更新一次。
- 世界模型仅使用混合真实数据训练，默认每 100 个真实步更新 5 次，独立验证集监测 next-observation MSE 和 reward MSE。
- 时间限制 `truncated` 不当作真正环境终止 `terminated`，Critic 可以 bootstrap。
- `dev_seed=90000` 起的 8 个评估 episode 用于每 500 环境步诊断与挑选最佳 checkpoint；最终 `evaluation.seed=80000` 起的 100 个 episode **只用于最终报告，不参与调参或选择**。
- 评估明确分为 source（原始 Stage5）、warmstart（增加 200 次离线更新）、final（在线最终）、dev_best（按开发集回报选出）。
- 训练阶段 `snapshots/step_XXXXXXX/` 保存可直接加载的 SAC、Diffusion、World checkpoint；最终模型存 `checkpoints/stage61`，所有路径拒绝覆盖。

> 注意：本版的 Diffusion Q 与 imagined-return 来自**冻结初始 SAC critic**；即便 full 组 SAC 更新，Diffusion 指导仍保持冻结，这是特意设置的稳定性机制。该设计不会验证“在线 Critic 参与 Diffusion 更新是否能改进”，那属于下一轮消融。

## 4. 安装文件

把 `Stage6_1_Stability_Fix_Patch.zip` 解压到原仓库根目录，保留原有的 `models/`、`scripts/`、`configs/`、`tests/`、`slurm/` 层级。

包含：

```text
README_STAGE6_1.md
models/stage61/__init__.py
models/stage61/core.py
scripts/stage61_train.py
scripts/stage61_eval.py
scripts/stage61_aggregate.py
configs/stage61_{frozen,diffusion_only,world_diffusion,conservative_full}_s{43,44,45}.yaml
slurm/stage61_train_l40.sbatch
slurm/stage61_eval_l40.sbatch
tests/test_stage61.py
```

本补丁假设你当前 `stage6-worldmodel-rl` 分支已经具备 Stage5/5.1、Stage6 和以下源输入路径：

```text
data/pendulum/train.npz
data/pendulum/val.npz
checkpoints/hybrid/offline_stable_offline.pt
checkpoints/stage5/replicas/{43,44,45}/world_ensemble.pt
checkpoints/stage5/replicas/{43,44,45}/diffusion_rl.pt
```

如果实际路径不同，逐个修改 YAML 中对应的 `data`、`sac.checkpoint`、`world_model.checkpoint`、`diffusion.checkpoint`，不要修改已有 checkpoint 内容。以上数据和 checkpoint **不包含在补丁 ZIP 中**。

## 5. 本地/计算节点 smoke test

先在项目根目录执行：

```bash
python -m pytest -q tests/test_stage61.py
```

GPU 交互节点（不能在登录节点直接用 CUDA）：

```bash
python scripts/stage61_train.py \
  --config configs/stage61_conservative_full_s43.yaml \
  --device cuda --smoke
```

`--smoke` 输出到 `runs/stage61_smoke/` 和 `checkpoints/stage61_smoke/`。此命令拒绝覆写，若要重跑请改用新的项目副本或更改 smoke 输出路径；**不要误删正式训练/原版 Stage6 文件**。

## 6. L40 Slurm 训练

在登录节点、项目根目录操作：

```bash
mkdir -p logs
PYTHON_BIN="${PYTHON_BIN:-/home/hlx/.local/miniconda/envs/rl_stage42/bin/python}"
"$PYTHON_BIN" -m pytest -q tests/test_stage61.py
TRAIN_ID=$(sbatch --parsable slurm/stage61_train_l40.sbatch)
TRAIN_ID=${TRAIN_ID%%;*}
echo "Training job: $TRAIN_ID"
```

默认提交 12 个任务：`--array=0-11%1`，依次对应 4 组 × 3 个种子；`%1` 限制一次只运行一个任务，降低共享 GPU 压力。Slurm 文件**不包含 `--mem`**。

待全部训练完成（或者希望自动在全部成功后评估），执行：

```bash
sbatch --dependency=afterok:$TRAIN_ID slurm/stage61_eval_l40.sbatch
```

本轮 `evaluation.seed=80000` 是最终报告的保留集合。若训练结果不理想，应根据 **90000+ 开发集** 修订并重新完成所有对照，不能不断在 80000+ 上挑参数。

```bash
python scripts/stage61_aggregate.py
```

文件位置：

```text
runs/stage61/{variant}/s{seed}/updates.csv
runs/stage61/{variant}/s{seed}/episodes.csv
runs/stage61/{variant}/s{seed}/dev_metrics.csv
runs/stage61/{variant}/s{seed}/snapshots/step_*/{sac,world_model,diffusion}.pt
runs/stage61/{variant}/s{seed}/evaluation/evaluation_summary.json
runs/stage61/analysis/{per_seed,aggregate}.csv
checkpoints/stage61/{variant}/s{seed}/{sac,world_model,diffusion,warm_diffusion}.pt
```

## 7. 评估与科研解释

首先比较：

1. `diffusion_warmstart - diffusion_source`：额外离线训练自身的影响。
2. `diffusion_final - diffusion_warmstart`：在线数据更新的影响。
3. `diffusion_dev_best - diffusion_warmstart`：开发集模型选择后的影响（最终仍由保留种子报告）。
4. `sac_final - sac_source`：只有 full 组应该发生实质更新。
5. `planner_final - planner_source`：若更新后的世界模型通过固定验证集阈值，再评估规划表现。

还要看 `sac_q_on_teacher_actions`、`sac_actor_drift`、`fixed_diff_anchor`、`world_model.next_obs_mse` 等日志。Q 数值不是 Return，不能只看 `q_mean` 下结论。报告跨训练种子统计（3 个种子独立；100 个测试 episode 不可直接当作独立训练重复）。

已知局限：Pendulum 单任务、每组只 3 训练种子、离线数据由已训练 SAC 采集、低频 SAC 更新尚未调优、物理环境完全模拟、开发集只有 8 episodes、并无潜空间 RSSM，也没有在线策略驱动的主动数据收集。**设计目的是找到稳定机制而不是提前证明性能提升。**

## 8. 验证状态

在一个重建的 Stage5/5.1 + Stage6 源码快照上，Stage6.1 使用项目内置 toy 控制环境运行了 CPU 端到端测试，包含 4 组消融、低 LR Hybrid SAC、固定采样数据一致性、输出覆写保护及最终评估。正式 Pendulum-v1/L40 尚需在你当前 Git 工作区验证。

另需注意：用历史源文件组合重建的旧阶段代码存在一个**原有版本接口不一致**（旧 `diffusion_rl_loss` 不接受 `bootstrap_weight`，但部分 Stage5.1/Stage6 脚本会传入该参数），导致旧阶段部分回归测试失败。本补丁新建独立 loss 调用路径，不覆盖旧文件，也不声称自动修复此前已有的接口不一致。如果你当前 Stage6 已跑通，就先保留其版本；请优先运行 `tests/test_stage61.py` 确认实际兼容性。

## 9. Git 提交

建议从已经推送的 `stage6-worldmodel-rl` 创建 `stage6.1-stability-fix` 分支。先检查并处理已有未提交改动，再切换。只暂存 README、`stage61*` 新增代码配置和测试；**不使用 `git add .`、`git reset --hard` 或 `git clean -fd`**，避免误提交或者丢失实验数据。
