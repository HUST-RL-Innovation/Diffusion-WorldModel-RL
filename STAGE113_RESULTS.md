# Stage 11.3　冻结 IQL 的独立 FQE 对照

在 323 个新状态上，直接用 FQE 排序比原评分的 80 步分支回报高 **2.86**，配对 95% 区间为 **[0.05, 5.73]**，约收回原评分到同池事后最优差距的十分之一。FQE 均值仍比直接 IQL 低 **8.99**，比池中最接近 IQL 动作的规则低 **8.02**。闭环里，直接 FQE 排序得到 **13.79**，低于原规划器的 **55.10** 和直接 IQL 的 **1326.09**。这次拟合能够改善单步替换的选择，持续重规划仍会大幅损失回报。

## 拟合和评估协议

沿用 Walker2d-v4 上种子 43、44、45 的冻结 IQL、扩散提议和集成世界模型。FQE 为每个 IQL actor 单独拟合一个价值函数。训练使用 Minari `mujoco/walker2d/medium-v0` 的 940 个训练回合、900,214 条转移。104 个独立验证回合的 99,399 条转移只用于记录 Bellman 残差。每个模型用 30,000 次梯度更新，固定使用末次检查点。目标为 `r + 0.99(1−terminated) Q_target(s', π_IQL(s'))`，其中 `π_IQL` 执行与基线相同的确定性动作。处理终止时用 Minari 的真实 `terminations`。训练保持原始回报单位的输出，输入观测标准化参数来自训练分区。

分支评估在 Stage 11.2 的归档状态和独立新状态上使用同样的比较方法。固定 32 个扩散候选，先重建每个状态和候选池，再用已保存的真实 80 步 IQL 续跑回报评估排序。候选池的可达回报上限由同池事后最优定义。部署用的两类分数是直接 `Q_FQE(s,a)`，以及两步世界模型回报加匹配 IQL actor 的 FQE 末端 Q。两类分数各加一个回退版本，其最高候选分数超过同状态下 IQL 自身首动作的分数时才介入。门槛固定为零。训练和门槛均独立于这些仿真回报。

独立闭环使用 `240000–240015` 的 16 个 reset，每种方法共 48 个完整回合。在同一 reset、模型种子及时间步对齐扩散采样随机流。不同方法执行不同动作后会访问各自的状态。回合回报为未折扣总和。分支与闭环区间都用 20,000 次共享 reset 块配对重采样，条件为这三个冻结模型。

## 同池分支结果

归档组为 Stage 11.2 的 537 个状态和 20 个 reset。新组用 `250000–250011` 的 12 个 reset，三个模型和三种状态来源共得到 323 个可达快照，其中一条轨迹在目标快照前终止。两个组共得到 860 个状态。所有重建候选和直接 IQL 首动作均与原始记录逐项一致，回放观测最大误差为 4.76×10⁻⁷。

| 首动作选择规则 | 归档状态中相对直接 IQL | 新状态中相对直接 IQL |
| --- | ---: | ---: |
| 原评分 | −11.44 | −11.85 |
| 直接 FQE 排序 | −7.71 | −8.99 |
| 两步世界模型加 FQE 末端价值 | −8.40 | −9.78 |
| 直接 FQE 排序，允许回退 | −8.15 | −9.21 |
| 两步世界模型加 FQE，允许回退 | −8.39 | −9.86 |
| 同池均匀随机选择的期望 | −5.66 | −4.99 |
| 选离 IQL 首动作最近的候选 | −0.94 | −0.97 |
| 同池事后最优 | +17.69 | +17.10 |

直接 FQE 相对原评分的归档改善为 +3.73 [1.87, 5.48]，新状态改善为 +2.86 [0.05, 5.73]。两步世界模型加 FQE 在新状态上的配对改善为 +2.07 [−1.29, 5.43]。在新状态上，直接 FQE 回退规则允许 323 个状态中的 300 个介入，其中 155 个实际回报低于直接 IQL。两步世界模型的回退规则允许 310 个状态介入，其中 159 个实际回报低于直接 IQL。正预测优势在这些状态里很常见，零门槛过滤掉的候选有限。

## 完整回合结果

| 方法 | 平均回合回报 | 相对直接 IQL | 回合内介入比例 |
| --- | ---: | ---: | ---: |
| 直接 IQL | 1326.09 | 0.00 | 0.0% |
| 原评分规划 | 55.10 | −1270.99 [−1491.66, −1055.24] | 100.0% |
| 直接 FQE 排序 | 13.79 | −1312.30 [−1527.18, −1107.75] | 100.0% |
| 两步世界模型加 FQE | 5.68 | −1320.41 [−1537.53, −1115.06] | 100.0% |
| 直接 FQE 排序，允许回退 | 15.27 | −1310.82 [−1527.12, −1105.35] | 90.9% |
| 两步世界模型加 FQE，允许回退 | 3.75 | −1322.34 [−1539.91, −1116.80] | 96.7% |
| 逐步选离 IQL 动作最近的候选 | 833.15 | −492.94 [−738.76, −222.29] | 100.0% |

介入比例按该方法全部回合步数加权。FQE 拟合的对象是冻结 IQL 的折扣价值。分支实验在只替换一次首动作后交回 IQL，闭环则会反复选择新动作，两种结果分别对应不同决策过程。FQE 的验证 Bellman 残差只检查离线日志分区内的拟合。临近基线动作是本轮最强的候选池选择基线，直接 IQL 仍是最强闭环基线。

## 结果与复现

hep0 使用现有 `rl_stage42` CPU 环境。独立分支采集作业为 `9192`，FQE 拟合为 `9205`，正式分支评分为 `9210`，闭环为 `9211`。训练、分支评分和闭环试跑分别为 `9204`、`9206` 和 `9207`。档案内包含这些作业的原始输出、FQE 检查点、训练曲线、独立分支与实际执行的评估脚本。

[分支汇总](docs/results/stage113/branch_summary.csv) · [闭环汇总](docs/results/stage113/closed_loop_summary.csv) · 原始数据、检查点和日志（本地归档 `hep0_stage113_jobs_9205_9210_9211.tar.gz`）

[训练代码](scripts/stage113_train_fqe.py) · [分支评分代码](scripts/stage113_eval_fqe.py) · [闭环代码](scripts/stage113_closed_loop.py) · [分支汇总代码](scripts/stage113_summarize_fqe.py)

在有原始 Walker2d 检查点和 Stage 11.2 分支文件的 hep0 项目根目录运行。将 `archived` 指向 Stage 11.2 的归档分支 CSV 所在目录。

```bash
repo="$PWD"
out="$repo/runs/stage113_repro"
archived="$repo/runs/stage112_walker_scoring_20261212"
mkdir -p "$out/fresh"
fresh_job=$(STAGE112_CODE_DIR="$repo/scripts" sbatch --parsable --chdir="$out" \
    "$repo/slurm/stage112_probe.sbatch" "$repo" "$out/fresh" 250000 3)
train_job=$(STAGE113_CODE_DIR="$repo/scripts" sbatch --parsable --chdir="$out" \
    "$repo/slurm/stage113_fqe_train.sbatch" "$repo" "$out" 30000)
STAGE113_CODE_DIR="$repo/scripts" sbatch --chdir="$out" --dependency="afterok:${fresh_job}:${train_job}" \
    "$repo/slurm/stage113_fqe_branches.sbatch" "$repo" "$out" "$archived"
STAGE113_CODE_DIR="$repo/scripts" sbatch --chdir="$out" --dependency="afterok:${train_job}" \
    "$repo/slurm/stage113_fqe_closed_loop.sbatch" "$repo" "$out" "$out" 240000 4
```

待作业完成后汇总。

```bash
python scripts/stage113_summarize_fqe.py "$out"/branch_*_s*.csv --out "$out/branch_summary.csv"
python scripts/stage112_summarize_closed_loop.py "$out"/loop_s*.csv --out "$out/closed_loop_summary.csv"
```
