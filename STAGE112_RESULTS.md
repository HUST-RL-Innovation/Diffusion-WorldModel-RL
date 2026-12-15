# Stage 11.2　Walker2d 候选评分对照

## 结论

在固定的扩散候选池里，直接复用 IQL 检查点的原生 critic，并把想象中的续跑策略也换成 IQL，没有收回 Stage 11.1 的选优差距。相对于原评分，完全匹配 IQL 的评分使真实 80 步分支回报再下降 **1.36**，配对区间为 **[−2.40, −0.34]**。在另一批 reset 的闭环评估中，它的平均未折扣回合回报为 **12.67**，原规划器为 **54.15**，直接 IQL 为 **1337.39**。从候选中选最接近 IQL 动作的简单规则达到 **987.56**，整体仍比直接 IQL 低 **349.83**。

这组数据支持继续研究分支动作的长期价值排序，也给出了两个需要超过的基线，即直接执行 IQL 和从候选池选离 IQL 最近的动作。IQL 原生 critic 使用 expectile 训练。这个实验测到了复用现成权重的结果，对部署策略独立拟合的 FQE 仍需独立检验。

## 固定候选池的分支评估

沿用 Stage 11.1 的 Walker2d-v4、冻结扩散提议、集成世界模型及 IQL 和 TD3+BC 检查点。三个模型种子为 43、44、45。每个模型使用 `210000–210019` 共 20 个新 reset，按 TD3+BC、IQL 及原 `K=4` 规划器访问状态，在第 5、15、30 步保存可达快照。规划器组有三次在第 30 步前结束，最终三组分别得到 180、180、177 个状态。每个状态固定 32 个候选，各自接 IQL 或 TD3+BC 续跑，并配对相同策略从第一步开始直接控制的分支。共核验 537 个状态、35,442 条记录，回放观测最大误差为 4.76×10⁻⁷。

模型评分使用相同的两步世界模型、折扣和分歧罚项，交叉替换续跑 actor 与末端 Q。每个对照都在同一池选首动作。分支以折扣 0.99 执行最多 80 步，遇环境终止或截断即结束。表中区间按共享 reset 块配对重采样 20,000 次，条件是在三个冻结模型上，模型种子等权。事后最优由真实仿真分支回报确定，诊断可用动作的上限。

| K=32 的首动作选择规则 | IQL 续跑相对直接 IQL | TD3+BC 续跑相对直接 TD3+BC |
| --- | ---: | ---: |
| 原评分，TD3+BC actor 与 Q | −11.44 [−12.74, −9.99] | −8.39 [−10.42, −6.51] |
| 只换 IQL actor | −12.87 [−13.86, −11.90] | −7.96 [−9.46, −6.49] |
| 只换 IQL Q | −13.59 [−15.63, −11.58] | −8.59 [−10.19, −7.15] |
| IQL actor 与 Q 都换 | −12.80 [−14.14, −11.61] | −8.24 [−10.05, −6.59] |
| 直接用 IQL Q 排序 | −12.05 [−13.94, −10.15] | −6.29 [−7.50, −5.15] |
| 选最接近续跑策略首动作的候选 | −0.94 [−2.58, +0.66] | +0.94 [−0.37, +2.22] |
| 从原池均匀选择的期望 | −5.66 [−6.60, −4.42] | −1.12 [−2.08, −0.14] |
| 同池事后最优 | +17.69 [16.51, 18.98] | +23.94 [22.60, 25.28] |

原评分在两个真实续跑分支上都落后于同池均匀选择的期望。IQL 分支上，只替换想象 actor、只替换末端 Q 及同时替换两者，相对原评分的配对差分别为 −1.44 [−2.60, −0.33]、−2.15 [−3.62, −0.67] 和 −1.36 [−2.40, −0.34]。在 IQL 自己访问的状态上，原评分和完全匹配评分相对直接控制分别为 −19.99 和 −21.64，同池事后最优为 +12.47。

## 独立 reset 的闭环评估

三个模型各用 `230000–230015` 共 16 个独立 reset，每种方法 48 个完整回合。模型权重冻结。规划方法在每步重新抽取 32 个扩散动作并执行当步选中的动作。相同模型种子、reset 和时间步共用扩散随机数。执行不同动作后各方法进入自己的状态轨迹，此时条件候选池也会随状态变化。表中回合回报未折扣，区间为 20,000 次共享 reset 块的配对差。

| 方法 | 平均回合回报 | 相对直接 IQL | 平均步数 |
| --- | ---: | ---: | ---: |
| 直接 IQL | 1337.39 | 0.00 | 296.29 |
| 原评分规划 | 54.15 | −1283.24 [−1544.30, −1047.09] | 117.52 |
| 匹配 IQL actor 与 Q 的规划 | 12.67 | −1324.72 [−1578.02, −1092.35] | 28.58 |
| 直接用 IQL Q 逐步选动作 | 6.38 | −1331.01 [−1586.43, −1097.42] | 31.29 |
| 逐步选池中离 IQL 动作最近的动作 | 987.56 | −349.83 [−595.86, −109.24] | 258.40 |

## 结果与复现

hep0 CPU 试跑作业为 `9166`（分支）和 `9179`（闭环），正式作业为 `9167`（分支）和 `9180`（闭环）。24 个正式数组任务全部正常退出。运行沿用 `rl_stage42` 的 Gymnasium 1.4.0、MuJoCo 3.3.4 和 PyTorch 2.6.0 环境。

[分支汇总](docs/results/stage112/matched_summary.csv) · [配对因素对照](docs/results/stage112/contrasts.csv) · [逐模型种子](docs/results/stage112/seed_summary.csv) · [逐状态](docs/results/stage112/state_summary.csv) · [闭环汇总](docs/results/stage112/closed_loop_summary.csv) · 原始数据和日志（本地归档 `hep0_stage112_jobs_9167_9180.tar.gz`）

[分支评估](scripts/stage112_walker_score_probe.py) · [闭环评估](scripts/stage112_walker_closed_loop.py) · [分支汇总代码](scripts/stage112_summarize_score_probe.py) · [闭环汇总代码](scripts/stage112_summarize_closed_loop.py) · [分支 Slurm 脚本](slurm/stage112_probe.sbatch) · [闭环 Slurm 脚本](slurm/stage112_closed_loop.sbatch)

从项目根目录在有冻结检查点的 Slurm 环境运行。

```bash
repo="$PWD"
out="$repo/runs/stage112_repro"
mkdir -p "$out"
STAGE112_CODE_DIR="$repo/scripts" sbatch --chdir="$out" "$repo/slurm/stage112_probe.sbatch" \
    "$repo" "$out" 210000 5
STAGE112_CODE_DIR="$repo/scripts" sbatch --chdir="$out" "$repo/slurm/stage112_closed_loop.sbatch" \
    "$repo" "$out" 230000 4 --modes direct_iql original_plan matched_iql_plan native_iql_plan near_iql_plan
```

待作业完成后用同一环境汇总。

```bash
python scripts/stage112_summarize_score_probe.py "$out"/probe_s*.csv \
    --out-dir "$out/summary" --candidate-counts 4 32
python scripts/stage112_summarize_closed_loop.py "$out"/loop_s*.csv \
    --out "$out/summary/closed_loop_summary.csv"
```
