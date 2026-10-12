# Stage5.1 补充实验：训练期梯度轨迹 + Imagine 终端 Q 消融

> 适用：已安装 `Stage5_1_Ablations_Patch.zip` 和 `Stage5_1_Gradient_Continuation.zip` 的 Stage5.1 仓库。
>
> **必须先完成/归档 Stage5 与 Stage5.1，确认远程工作树版本。不要对正在运行的训练代码应用补丁。**

## 1. 科学问题与实验设计

已知终点诊断结果：Full 的 Imagine 加权参数梯度比 BC 小得多，直接 Q 与完整 Imagine 梯度同向，去掉 Imagine 终端 Critic 后与 Q 梯度方向可能相反。现在要检验**整个训练过程**是否持续如此，以及这种现象是否影响真实环境 Return。

保留冻结 SAC Critic、五成员世界模型、Diffusion BC 初始化、4000 更新、K=4/H=2/Trust=1 和训练种子 43/44/45。仅改变 Imagine 目标：

| 实验 | 直接 Q 权重 | Imagine 权重 | Imagine 终端 Q 系数 | 意义 |
|---|---:|---:|---:|---|
| `full_retrain` | 0.25 | 0.10 | 1.0 | 重新训练 Full，匹配新实验的所有细节 |
| `no_terminal_q` | 0.25 | 0.10 | 0.0 | 保留模型预测的短时回报和不确定性惩罚，删除终端 SAC Q |
| `no_imagine_control` | 0.25 | 0.0 | 1.0（无实际作用） | 新一轮从同一初始权重训练的 No-Imagine 对照 |

完整公式：

`G_H = sum_t gamma**t * (r_world_t - uncertainty_weight * disagreement_t) + bootstrap_weight * gamma**H * Q_SAC(s_H, pi_SAC(s_H))`

`L = BC + 0.25 * Qloss + 0.10 * (-mean(G_H)/clamp_min(std(G_H),1)) + 0.5 * Anchor`

**重要科研限制：** 去掉终端 Q 也会改变 Imagine 回报的数值尺度、每批标准差和归一化效果，因此无法仅根据 Return 差异断言“终端 Q 有/没有独立信息”。训练日志和梯度诊断需一起比较。

## 2. 下载后安装（在远程仓库根目录）

先确认 `git status --short`、是否在预期分支，且没有正在运行的 Stage5/5.1 作业。

```bash
cd ~/workspace/Diffusion-WorldModel-RL
git branch --show-current
git status --short
squeue -u "$USER"
# 上传下载的 ZIP 到此目录
unzip -n Stage5_1_Supplement_Experiments.zip -d .
# 以下两个文件是在现有 Stage5.1 已打过补丁的状态上进一步做的小改动
git apply --check patches/stage51_supplement.patch
git apply patches/stage51_supplement.patch

/home/hlx/.local/miniconda/envs/rl_stage42/bin/python scripts/stage51_supp_config.py
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python scripts/stage51_supp_config.py --check
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python -m pytest -q tests/test_stage51_supplement.py tests/test_stage51_gradient_probe.py tests/test_stage51_ablations.py
```

如 `git apply --check` 报冲突，**停止，不要用 `patch -f`、`git reset --hard`、强行覆盖文件**。先核对远程文件，必要时提供 diff。

## 3. CPU 快速 smoke（与正式结果物理隔离）

```bash
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python -u \
  scripts/stage51_supp_train.py --task-index 0 --device cpu --smoke-steps 2
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python -u \
  scripts/stage51_supp_probe.py --task-index 0 --device cpu \
  --smoke --batches 1 --batch-size 16
```

此步骤使用 `runs/stage51_supplement_smoke/` 和 `checkpoints/stage51_supplement_smoke/`，不会占用正式结果路径。**再次执行将安全报错**；如已经完成 smoke，可以直接进行正式任务。

## 4. L40 正式训练、梯度诊断和环境评估

在 `hepnode0` 登录节点运行（脚本本身由 Slurm 安排 GPU；不要在登录节点做正式 GPU 训练）：

```bash
cd ~/workspace/Diffusion-WorldModel-RL
TRAIN_ID=$(sbatch --parsable slurm/stage51_supp_train_l40.sbatch)
echo "Train array: $TRAIN_ID"
# 训练完成后读取中间 checkpoint 做梯度轨迹评估
PROBE_ID=$(sbatch --parsable --dependency=afterok:${TRAIN_ID} slurm/stage51_supp_probe_l40.sbatch)
echo "Probe array: $PROBE_ID"
# 只有确定不再用这批环境种子调参后，再做最终留出评估
EVAL_ID=$(sbatch --parsable --dependency=afterok:${TRAIN_ID} slurm/stage51_supp_eval_l40.sbatch)
echo "Holdout array: $EVAL_ID"
squeue -u "$USER"
```

每种任务都是 `--array=0-8%1`，每任务申请 1×L40、4 CPU 核，**所有 Slurm 脚本均不包含 `#SBATCH --mem`**。若不想先碰最终留出环境，请仅提交 TRAIN 和 PROBE，之后另行提交 EVAL。

任务索引：`0..2` = full_retrain/s43..s45；`3..5` = no_terminal_q/s43..s45；`6..8` = no_imagine_control/s43..s45。

## 5. 产物及安全性

- `configs/stage51_supp_<variant>_s<seed>.yaml`：锁定配置，任何已有不一致配置拒绝覆盖。
- `checkpoints/stage51_supplement/<variant>/s<seed>/diffusion_rl.pt`：最终策略。
- `checkpoints/stage51_supplement/<variant>/s<seed>/snapshots/step00000.pt`, `step00050.pt`, ... `step04000.pt`：训练过程权重。
- `runs/stage51_supplement/<variant>/s<seed>/diffusion_training.csv`：损失与回报日志。
- `runs/stage51_supplement/<variant>/s<seed>/train_provenance.json`：输入 SHA256、随机种子等。
- `runs/stage51_supplement/gradient_probes/<variant>/s<seed>/gradient_trajectory.csv`：梯度随步数变化的曲线数据。
- `runs/stage51_supplement/<variant>/s<seed>/holdout_eval/`：新的真实环境评估。

最终环境评估仅使用 **70000—70099** 的 reset 种子，**这批种子应保持最终留出用途，不要看结果后用来反复选超参**。梯度探针只使用 `val.npz`；各变体同一训练种子使用相同验证样本和相同 DDPM 随机数，便于配对比较。历史 `60000—60099` 不参与本次调参。

所有训练与诊断输出均采取存在即报错保护，不改旧模型/旧日志。若训练中断，请先保存日志和中间快照，本版本**没有提供支持无损恢复优化器状态的断点续训**；不得简单重复运行覆盖。

## 6. 汇总、解释与下一步

梯度轨迹先完成时：

```bash
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python scripts/stage51_supp_aggregate.py --gradients-only
```

最后 9 份 holdout 都完成时：

```bash
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python scripts/stage51_supp_aggregate.py
```

输出：`runs/stage51_supplement/analysis_gradients_only/` 和 `analysis_complete/`（再次执行会拒绝覆盖）。

分析时重点判断：
1. `grad_norm_weighted_imagine / grad_norm_weighted_bc` 是否整个训练轨迹都很低；
2. `grad_cos_q_imagine` 在 `no_terminal_q` 与 `full_retrain` 中方向差异是否持续存在；
3. 不含终端 Q 的 Imagine 是否产生更高的 Return、还是导致更严重的低回报尾部；
4. `no_imagine_control` 能否复制 `full_retrain` 的效果；
5. 统计按 **3 个训练种子**（共享数据、BC、SAC）而不是把 300 回合误当成 300 个独立训练实验。

本实验的目标是机制识别，不保证 Return 超过 SAC。无论结果如何，建议下一步在第二个连续控制任务复验，之后再根据导师意见引入在线微调或潜空间世界模型。
