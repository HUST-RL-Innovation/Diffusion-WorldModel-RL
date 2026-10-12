# Stage5.1 — Q 引导 / 世界模型想象回报训练损失消融

## 研究问题与现有边界

该阶段沿用 Stage5 Pendulum-v1 的固定离线数据、SAC 教师、Diffusion BC 初始化、训练种子 43/44/45 对应的世界模型和 `K=4, H=2, δ=1.0, world_full` 保守规划。**没有重训世界模型，也没有在线更新/潜空间 RSSM**。全组用相同的离线数据和训练步数 (4000)；训练 3 种随机种子，并共享更早阶段的 SAC 与 BC 预训练权重。

| 组 | 直接 Q 权重 | imagined 权重 | 初始化与模型 |
| --- | ---: | ---: | --- |
| full | 0.25 | 0.10 | 重用冻结的 Stage5 成品，不重新训练 |
| no_q | 0.00 | 0.10 | 从 Stage3 Diffusion BC 初始化重新微调 |
| no_imagine | 0.25 | 0.00 | 同上 |
| neither | 0.00 | 0.00 | 同上（**仍含 BC + SAC actor anchor**） |

`no_q` **只移除显式 `q_weight * q_loss`**；若 `imagined_weight>0`，`imagined_value` 仍以冻结 SAC Critic 的 terminal Q bootstrap 构造想象回报。`neither` 仍然保留 SAC actor anchor，因此不是纯 BC。所有组的 world-model trust planner **评估**逻辑不变：`no_imagine` 不代表评估时不用世界模型；它只是不以想象回报进行**训练**。这套因子消融测量的是给定其它项不变时的损失贡献，并非完全剥离所有 SAC 信息的对比。

## 远程安装与校验

上传 `Stage5_1_Ablations_Patch.zip` 到远程项目目录，先确认 Stage5 已有干净、保存的提交，再切换 `stage5.1-ablations`。**不要在 Stage5 原始分支上直接应用，也不要将 ZIP 中其它早期补丁重新叠加。**

```bash
cd ~/workspace/Diffusion-WorldModel-RL
git branch --show-current
git status --short
git log -1 --oneline
# 仅当 Stage5 已冻结提交、代码没有待保护的修改时执行：
git switch -c stage5.1-ablations

unzip -n Stage5_1_Ablations_Patch.zip -d .
git apply --check patches/stage51_stage5_core.patch
git apply patches/stage51_stage5_core.patch
PYTHON=/home/hlx/.local/miniconda/envs/rl_stage42/bin/python
"$PYTHON" scripts/stage51_make_configs.py --check
"$PYTHON" -m pytest -q tests/test_stage51_ablations.py tests/test_stage5.py tests/test_stage5_ddpm_alignment.py tests/test_stage5_trust_region.py tests/test_stage5_evaluation_bindings.py
"$PYTHON" -m compileall -q models/stage5 scripts/stage51_*.py
```

如 `git apply --check` 失败，**停止**并检查 `git diff`、源码是否已经包含相同更改；不要简单覆盖原源码。所有 Stage5 历史 checkpoint、runs、Slurm 日志均无需修改或移动。安装后可选择不把 `patches/` 纳入提交。

## 完整实验执行

检查输入文件是否存在（缺少任一件都需从先前 Stage5 正式实验恢复）：

```bash
for s in 43 44 45; do
  test -s "checkpoints/stage5/replicas/$s/world_ensemble.pt" || echo "Missing world $s"
  test -s "checkpoints/stage5/replicas/$s/diffusion_rl.pt" || echo "Missing Stage5 Full $s"
done
test -s checkpoints/diffusion_pendulum.pt
test -s checkpoints/hybrid/offline_stable_offline.pt
```

**先训练 9 个新策略，再评估 12 个配置**；Slurm 数组每次同时执行 1 个任务（可按 GPU 资源预算调整），没有 `#SBATCH --mem`：

```bash
cd ~/workspace/Diffusion-WorldModel-RL
TRAIN_JOB=$(sbatch --parsable slurm/stage51_train_l40.sbatch)
echo "Stage5.1 training array: $TRAIN_JOB"
EVAL_JOB=$(sbatch --parsable --dependency=afterok:${TRAIN_JOB} slurm/stage51_eval_l40.sbatch)
echo "Stage5.1 evaluation array: $EVAL_JOB"
squeue -u "$USER"
# 看一个任务的实时日志
tail -f "stage51_train_${TRAIN_JOB}_0.out"
```

训练数组任务对应：0–2 = no_q/s43–45；3–5 = no_imagine/s43–45；6–8 = neither/s43–45。评估数组任务对应：0–2 = full/s43–45；3–5 = no_q/s43–45；6–8 = no_imagine/s43–45；9–11 = neither/s43–45。评估先后在**同一批新的环境 seed 60000..60099** 上进行，100 episodes/策略，每组包含 SAC、Diffusion BC、直接 Diffusion RL、Trust WM+Diffusion RL。

**不要把这些 60000..60099 环境种子再用于调参数**。原 Stage5 已用过 30000、40000、50000 系列，60000 系列是 Stage5.1 新的留出评估，不代表完全无重复的独立研究，因为 teacher、离线数据、模型源都可能共享。

独立地跑某个训练任务作排查：

```bash
# 务必在 GPU 节点 Slurm 任务内执行，别在登录节点直接跑：
"$PYTHON" -u scripts/stage51_run.py --mode train --task-index 0 --device cuda
# 对已训练完成的任务，评估应先使用新 config/output_dir，不能覆盖原报告
```

完整评估完成后：

```bash
"$PYTHON" -u scripts/stage51_aggregate.py
cat runs/stage51/analysis/aggregate.csv
cat runs/stage51/analysis/paired_vs_full.csv
```

请记录所处 Git commit、Slurm ID、每个 seed 的训练源哈希（自动写入 provenance 文件）和训练/评估耗时；检查 `diffusion_training.csv` 中关闭项为 0、且 loss 有限。诊断脚本会随评估保存 `action_diagnostics.json`（动作边界饱和率、与 SAC actor 偏差、冻结 Critic Q、模型分歧度），但这些都是离线测试观测上的**代理诊断**，不是部署安全指标。

输出目录：新权重 `checkpoints/stage51/{no_q,no_imagine,neither}/s{43,44,45}/diffusion_rl.pt`；CSV/JSON `runs/stage51/{variant}/s{seed}/`；汇总 `runs/stage51/analysis/`。Full 始终读取旧权重 `checkpoints/stage5/replicas/{seed}/diffusion_rl.pt`。生成的 12 个配置位于 `configs/stage51_*.yaml`。

## 中断、重复任务与结果解释

- 新训练与评估的写入模式**拒绝覆盖**已有 checkpoint/CSV/JSON。中途失败后不要直接提交相同任务“强制覆盖”；应先备份失败产物、检查日志及是否有完整文件，再选用新的输出路径重做。创建的 `train_provenance.json`/`eval_provenance.json` 是占位锁和来源记录，失败时可能留下；应保留失败记录。
- 当前原 Stage5 脚本还有旧式覆盖行为，本补丁为 Stage5.1 使用的 `--fail-if-exists` 新训练参数；旧任务不受影响。
- `aggregate.csv` 将 3 个训练 seed 的 episode 均值汇总。`paired_vs_full.csv` 每个训练 seed 的相同 reset seed 配对差；额外提供跨训练种子的 Student-t (df=2) 95% 粗略区间，不应将 300 个 episode 当作 300 个训练样本，更不能忽略共享数据/teacher。
- 如果训练收益主要来自 imagined 的 terminal-Q bootstrap，则 No-Q 与 Full 可能接近，**不能因此断言 Critic 不重要**；要彻底分析这一点需加入 `bootstrap_weight=0` 的另一组消融。
- 真实环境的 100 episodes 仅用于评价（不参与本阶段的在线学习更新）。最重要结论是各损失项在当前任务、固定 teacher 与模型条件下的效应及不确定性，而不是声称全面优于 SAC。
