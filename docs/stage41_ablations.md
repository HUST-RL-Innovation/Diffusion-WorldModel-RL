# Stage4.1：离线→在线混合强化学习消融实验

## 目标与当前基线

基于 Stage4 稳定版 `HybridSACAgent`，只研究**在线微调机制**：

1. 固定离线经验占比 `offline_fraction` 的选择；
2. 在线 BC 约束的线性衰减、固定、不使用；
3. 在线 Actor / Critic / 温度优化器学习率的同步缩放。

不改变原有 World Model、Diffusion BC、离线数据划分、SAC 主体结构。

此前 Pendulum-v1 50-episode paired evaluation（单次训练）：

| Method | Return |
|---|---:|
| Offline | -139.013 |
| Hybrid @ 10000 steps | -141.756 |
| Online-only @ 10000 steps | -136.866 |

这些差别在之前的配对评估中并不显著，因此 Stage4.1 的目标是**寻找机制原因和稳定性趋势**，不是预先断言某个参数会胜出。

## 改动文件

- `configs/stage41_pendulum.yaml`：Stage4.1 专用配置（保留 Stage4 baseline 参数）。
- `scripts/train_hybrid.py`：增加 `--offline-checkpoint` 与 `--seed`；在线学习率倍数、在线 BC 与采样比例方案、按评估时点保存 checkpoint；每次独立实验保存参数/来源信息。
- `utils/ablation_schedule.py`：独立可测的比例、正则、学习率控制函数。
- `scripts/run_stage41.py`：批量生成配置、逐实验运行、复用已完成实验和维护 manifest。
- `scripts/evaluate_stage41.py`：按相同环境 reset seeds 评估每个 checkpoint，在 **online training seeds** 层聚合回报与配对差分。
- `scripts/plot_stage41.py`：输出消融 learning curve PNG。
- `tests/test_stage41.py`：单测和 Toy 环境端到端回归。

## 实验设计

所有 variant 从**同一个** `checkpoints/hybrid/offline_stable_offline.pt` 开始；这样可以避免每个 variant 重新做 13,500 次离线更新。

| Variant | 相对 Stage4 baseline 的变化 |
|---|---|
| `baseline` | 原始 Stage4：offline fraction 0.75→0.20、BC 3.0→0.1、LR×1 |
| `ratio_025` | 离线采样恒定 25%，其他同 baseline |
| `ratio_050` | 离线采样恒定 50% |
| `ratio_075` | 离线采样恒定 75% |
| `bc_fixed` | BC 全程固定 3.0，其他同 baseline |
| `bc_off` | 在线 BC 全程关闭，其他同 baseline（离线 BC 仍保留） |
| `lr_half` | 在线 Actor/Q/alpha LR 均乘 0.5 |
| `lr_fifth` | 在线 Actor/Q/alpha LR 均乘 0.2 |

注意：在线 Actor 的 Q term 默认维持 Stage4 原始实现的**未归一化**模式（`normalized_actor_q: false`），以保证消融时除目标自变量以外其他机制不变。离线阶段仍继续使用已修复的归一化 Q 项。将来可以单独增加归一化在线 Q 的实验，但不要把它混进三组单因子消融中。

## 使用说明：先做小实验

从 Git 已保存的 Stage4 稳定版创建新分支：

```powershell
# 确认 Stage4 改动已提交后
 git switch -c stage4.1-ablations
python -m pytest -q tests/test_hybrid.py tests/test_stage41.py
```

检查路径：

```powershell
Test-Path checkpoints/hybrid/offline_stable_offline.pt
Test-Path data/pendulum/train.npz
Test-Path data/pendulum/val.npz
```

预览计划（不训练）：

```powershell
python scripts/run_stage41.py --families bc --seeds 42 --online-steps 1000 --eval-every 500 --dry-run --output-root runs/stage41_smoke --checkpoint-root checkpoints/stage41_smoke
```

实际运行仅 BC 一组、单个 seed 的小测试：

```powershell
python scripts/run_stage41.py --families bc --seeds 42 --online-steps 1000 --eval-every 500 --eval-episodes 2 --output-root runs/stage41_smoke --checkpoint-root checkpoints/stage41_smoke
```

评估：

```powershell
python scripts/evaluate_stage41.py --manifest runs/stage41_smoke/manifest.json --episodes 5 --steps 0,500,1000 --output-root runs/stage41_smoke/evaluation
```

## 正式试验（建议先一类再全部）

```powershell
# 只测试 BC，一颗在线训练种子
python scripts/run_stage41.py --families bc --seeds 42 --online-steps 10000 --eval-every 2000 --eval-episodes 10
```

然后增加其他类及多个 online training seeds。由于已经生成的 manifest 会校验设置，**新增 families/seeds 请使用新的输出目录**，例如：

```powershell
python scripts/run_stage41.py --families ratio,bc,lr --seeds 42,43,44 --online-steps 10000 --eval-every 2000 --eval-episodes 10 --output-root runs/stage41_full --checkpoint-root checkpoints/stage41_full
```

这需要 `8 variants × 3 seeds × 10000 steps = 240000` 次新增在线训练环境交互（不计评估）。建议根据机器速度分批开展，不要第一天盲目跑全套。

```powershell
python scripts/evaluate_stage41.py --manifest runs/stage41_full/manifest.json --episodes 50 --steps 0,2000,4000,6000,8000,10000 --output-root runs/stage41_full/evaluation

python scripts/plot_stage41.py --csv runs/stage41_full/evaluation/aggregate_curves.csv --output runs/stage41_full/evaluation/learning_curves.png
```

输出：

```text
runs/stage41_full/
  manifest.json
  configs/*.yaml
  <variant>_s<seed>/
    model_training.csv
    model_evaluations.csv
    model_summary.json
  evaluation/
    episode_returns.csv       # 每个评估 episode 的结果
    per_seed_curves.csv       # variant × ONLINE seed × step 的平均回报
    aggregate_curves.csv      # 每个 variant × step，在线种子之间的均值和 CI
    paired_vs_baseline.csv    # variant-baseline，同种子差，种子层 CI
    evaluation_summary.json
    learning_curves.png

checkpoints/stage41_full/
  <variant>_s<seed>/
    model_offline.pt           # online step=0
    model_step_00002000.pt
    model_step_00004000.pt
    ...
    model_best.pt
    model_last.pt
```

## 结果解释的限制

- 这批多 seed 消融**共享同一个离线预训练 checkpoint**。因此变化的仅是在线微调随机种子，而不是离线预训练随机种子。它们可用于检验在线微调机制对 seed 的敏感性，但**不是**完整的 end-to-end 多随机种子独立重复。
- `evaluate_stage41.py` 使用统一 reset seeds 评估，并将 evaluation interactions 与 training interactions 分开；评估数据不进入训练 ReplayBuffer。
- `aggregate_curves.csv` 的 CI 按不同 **online seeds** 的 episode-mean 回报计算，不是将 50×N 次 episode 当成 N×50 个独立训练。
- 如果只有 1 个 online seed，seed-level CI 显示为空；如果只有 2–3 个 seed，置信区间会很宽。不能只看曲线间小的均值差就声称显著。
- 共享 offline checkpoint 也意味着 `online_steps=0` 的所有 variant 分数必然相同；真正区别应该从在线微调后看。
- 同一固定离线数据集被不同 variant 重复使用，额外在线训练成本需要逐个实验统计；offline source data 采集成本不是 0，只是本轮额外新增离线数据为 0。
- 这版是 Stage4 工程基线上的单因子敏感性分析，不是 TD3+BC、IQL 或论文级 CQL 的标准复现。
