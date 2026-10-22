# Stage6.3 — 三个归因实验（A/B/C）

本目录是对 Stage5.1 / Stage6.1 的**归因补丁**，不修改已有 Stage5/6.1/6.2 源码，不覆盖已有
checkpoint、runs 或 Slurm 日志。三个实验分别回答：

- **A｜训练侧最小完整消融**：BC / anchor / Q / Imagine 四项中，到底是谁在起作用？
- **B｜规划侧 factorial**：trust region 和 world-model score 各自有没有用？对强底座（SAC）有没有用？
- **C｜在线侧正对照**：把 Stage6.1 的 1e-5 “near-no-op” 更新换成正常 LR + q_norm，在线数据到底能不能改变策略？

所有输出都在 `runs/stage63/` 与 `checkpoints/stage63/`，不会与旧实验冲突。

---

## 0. 前置条件

在远程仓库根目录：

```bash
cd ~/workspace/Diffusion-WorldModel-RL
PYTHON_BIN=/home/hlx/.local/miniconda/envs/rl_stage42/bin/python
mkdir -p logs
$PYTHON_BIN - <<'PY'
import torch
print(torch.__version__, torch.cuda.is_available())
PY
```

`torch.cuda.is_available()` 在登录节点为 False 是正常的；正式任务必须通过 Slurm 在 L40 上跑。

确认以下输入存在：

```bash
for s in 43 44 45; do
  test -s checkpoints/stage5/replicas/$s/world_ensemble.pt
  test -s checkpoints/stage5/replicas/$s/diffusion_rl.pt
  test -s checkpoints/stage61/conservative_full/$s/warm_diffusion.pt
done
test -s checkpoints/diffusion_pendulum.pt
test -s checkpoints/hybrid/offline_stable_offline.pt
```

本分支已经把实验代码放在 `scripts/`、`configs/`、`slurm/`，不需要再复制：

```bash
ls scripts/stage63_*.py configs/stage63_*.yaml slurm/stage63_*.sbatch | head
```

历史结果快照在 `docs/results/stage63/`，完整运行产物（CSV/JSON/checkpoint）在
`runs/stage63/` 与 `checkpoints/stage63/`，这些目录默认被 `.gitignore` 忽略。

---

## 1. 实验 A：训练侧 6 组匹配消融

### 设计

全部从**同一个** `checkpoints/diffusion_pendulum.pt` 初始化，使用相同数据、SAC teacher、
per-seed world model、4000 updates、batch 128、lr 1e-4。唯一差异是四项权重：

| variant | BC | Anchor | Q | Imagine | 作用 |
|---|---:|---:|---:|---:|---|
| `full_retrain` | 1.0 | 0.5 | 0.25 | 0.10 | 匹配复训的 full |
| `bc_only` | 1.0 | 0 | 0 | 0 | 预算匹配的纯 BC |
| `anchor_only` | 1.0 | 0.5 | 0 | 0 | 只看 anchor |
| `no_anchor` | 1.0 | 0 | 0.25 | 0.10 | 没有 anchor 时 Q/Imagine 能否工作 |
| `no_q` | 1.0 | 0.5 | 0 | 0.10 | Q 的边际贡献（Imagine 仍含 terminal Q） |
| `no_imagine` | 1.0 | 0.5 | 0.25 | 0 | Imagine 的边际贡献 |

评估使用**新** reset seeds `100000..100099`，每个 variant/seed 评估 SAC、Diffusion BC、
Diffusion RL、WM+trust planner。

### 生成配置并检查

```bash
$PYTHON_BIN scripts/stage63_a.py make-configs
$PYTHON_BIN scripts/stage63_a.py make-configs --check
```

### 提交训练（18 个任务：6 variants × 3 seeds）

```bash
TRAIN=$(sbatch --parsable slurm/stage63_a_train.sbatch)
echo "A train: $TRAIN"
squeue -u "$USER"
```

### 训练完成后评估

```bash
sbatch --dependency=afterok:${TRAIN} slurm/stage63_a_eval.sbatch
```

输出：

```text
runs/stage63/a/{variant}/s{seed}/diffusion_training.csv
runs/stage63/a/{variant}/s{seed}/evaluation_episodes.csv
runs/stage63/a/{variant}/s{seed}/evaluation_summary.json
checkpoints/stage63/a/{variant}/s{seed}/diffusion_rl.pt
```

---

## 2. 实验 C：在线 q_norm 正常 LR 正对照

### 设计

基于 `stage61_conservative_full`，只改在线更新强度：

- `sac_normalized_q=true`（沿用 Stage4.2 已验证的 q_norm）
- `sac_actor_lr=1e-4`, `sac_critic_lr=2e-4`, `sac_alpha_lr=1e-4`
- `sac_bc_weight=0.1`, `sac_cql_weight=0.05`, `sac_reference_weight=0.1`
- `policy_lr=3e-5`, `world_lr=3e-5`, `diff_reference_weight=0.1`
- 仍为 200 offline updates + 2000 online steps，`collection_policy=frozen_diffusion`
- final holdout 使用 **新** seeds `110000..110099`；dev 使用 `105000..105023`

这不是“更保守”，而是“真的会学”的正对照：如果 Stage6.1 的 no-op 是因为 LR 太小，
这里应该能看到 SAC / Diffusion / Planner 的实质变化；如果仍然崩，说明 q_norm + frozen
teacher 的组合在 2000 步预算下不够。

### 生成配置

```bash
$PYTHON_BIN scripts/stage63_c.py make-configs
$PYTHON_BIN scripts/stage63_c.py make-configs --check
```

### 提交训练（3 个 seed）

```bash
CTRAIN=$(sbatch --parsable slurm/stage63_c_train.sbatch)
echo "C train: $CTRAIN"
```

### 评估

```bash
sbatch --dependency=afterok:${CTRAIN} slurm/stage63_c_eval.sbatch
```

输出：

```text
runs/stage63/c_qnorm/s{seed}/dev_metrics.csv
runs/stage63/c_qnorm/s{seed}/updates.csv
runs/stage63/c_qnorm/s{seed}/evaluation/evaluation_summary.json
checkpoints/stage63/c_qnorm/s{seed}/{sac,world_model,diffusion,warm_diffusion}.pt
```

**C 的 `warm_diffusion.pt` 会被 B 用作 `warm` 规划底座**；如果 C 还没跑完，B 会自动回退到
`checkpoints/stage61/conservative_full/s{seed}/warm_diffusion.pt`，并在日志里打印实际路径。

---

## 3. 实验 B：规划侧 factorial（只推理）

### 设计

每个 seed 评估 18 个 cell：

```text
base  ∈ {diffusion, sac}
score ∈ {world_full, q_only, reward_only, random}
trust ∈ {none, 1.0}
+ diffusion/first/no-trust          # 不做排序的负对照
+ warm/world_full/trust1.0          # warm diffusion + base world/SAC
```

- 同一 base 的所有 cell 在每个 episode 使用**同一候选 RNG 流**，因此 score/trust 的差异是
  在相同候选集合上比较，而不是不同随机采样。
- `reward_only` 用 `uncertainty_weight=0`，只保留模型短期奖励，不含 terminal Q。
- `random` 在 trust 允许的候选里随机选，用来判断“world model score 是否真的比保守本身更有用”。
- 评估 reset seeds `101000..101099`，100 episodes/cell。

### 提交（3 个 seed，每个 seed 内部串行 18 个 cell）

```bash
# 建议在 C train 成功后再提交；若没有 C warm，会回退到 Stage6.1 warm
sbatch slurm/stage63_b_eval.sbatch
```

输出：

```text
runs/stage63/b/s{seed}/episodes_{cell}.csv
runs/stage63/b/s{seed}/summary_{cell}.json
```

断点续跑：已存在的 cell 会跳过；不会覆盖。若要重跑某个 cell，先把它移到备份目录。

---

## 4. 汇总

三个实验都完成后：

```bash
$PYTHON_BIN scripts/stage63_aggregate.py --experiment all
```

输出：

```text
runs/stage63/analysis/a_aggregate.csv
runs/stage63/analysis/a_paired_aggregate.csv
runs/stage63/analysis/a_summary.md

runs/stage63/analysis/b_aggregate.csv
runs/stage63/analysis/b_paired_aggregate.csv
runs/stage63/analysis/b_summary.md

runs/stage63/analysis/c_aggregate.csv
runs/stage63/analysis/c_vs_stage61.csv
runs/stage63/analysis/c_summary.md
```

也可以单独跑：

```bash
$PYTHON_BIN scripts/stage63_aggregate.py --experiment a
$PYTHON_BIN scripts/stage63_aggregate.py --experiment b
$PYTHON_BIN scripts/stage63_aggregate.py --experiment c
```

汇总只按**训练 seed** 聚合（n=3），100 个 episode 用于配对比较，不当作 100 个独立训练样本。

---

## 5. 怎么读结果（关键判断）

### A

- `bc_only` ≈ `full_retrain`：训练期 Q/Imagine/anchor 都没有实质作用，方法主要是“多训 BC”；
- `bc_only` 明显差、`anchor_only` ≈ `full_retrain`：主因是 **SAC actor 蒸馏（anchor）**；
- `no_anchor` 明显差：anchor 是稳定器；`no_anchor` 如果反而更好，说明 anchor 在拖后腿；
- `full_retrain` 与旧 `full` 差很多：旧 Stage5.1 主表的“full”不可直接用作匹配对照，后续报告要
  用 `full_retrain` 这一列。

### B

- `world_full/trust1 - world_full/trustnone`：trust region 的净效应；
- `world_full/trust1 - random/trust1`：在同样保守集合内，world-model score 是否比随机更好；
  如果 ≈ 0，说明真正起作用的是**保守候选筛选**，不是世界模型打分；
- `world_full/trust1 - q_only/trust1`：世界模型动力学/奖励项是否超过纯 Q；
- `sac/world_full/trust1 - sac/world_full/trustnone`：planner 对强底座有没有用；如果 ≈ 0，
  说明 planner 的收益只来自“修补弱 diffusion 底座”；
- `warm/... - diffusion/...`：warm-start 200 步离线更新本身的影响。

### C

- `paired:sac_final-minus-sac_source`：在线 SAC 是否真的变了；Stage6.1 低 LR 是 -0.44；
- `paired:diffusion_final-minus-diffusion_warmstart`：在线 diffusion 更新是否有效；
- `paired:planner_final-minus-planner_source`：注意这个比较包含 warm-start；要结合
  `diffusion_warmstart-minus-diffusion_source` 和 `planner_final` 的绝对值读；
- 与 `runs/stage61/conservative_full` 的 low-LR 结果并排看：如果 C 的 SAC 变化明显更大、
  但仍稳定，说明 Stage6.1 的“稳定”是 no-op；如果 C 崩了，说明 q_norm + frozen teacher 在
  这个预算下仍不够。

---

## 6. 资源与时间

| 实验 | 任务数 | 预计单任务 | 备注 |
|---|---:|---:|---|
| A train | 18 | 5–20 min | 4000 steps，小 MLP |
| A eval | 18 | 10–30 min | 4 policies × 100 episodes，含 planner |
| C train | 3 | 20–40 min | 2000 online steps + 200 offline |
| C eval | 3 | 10–20 min | 100 episodes × 6 policies |
| B eval | 3 | 1.5–3 h | 18 cells × 100 episodes，含 K=4/H=2 planner |

`--array=...%1` 一次只跑一个任务；如果集群空闲，可把 `%1` 改成 `%2`，但不要超过可用 L40 数。
Slurm 脚本**不含 `#SBATCH --mem`**。

---

## 7. 注意事项

- 所有输出“存在即拒绝覆盖”；失败后先看日志，不要直接删旧结果。
- A 的评估 seed 是 `100000+`，B 是 `101000+`，C 是 `110000+`，与历史实验的
  30000/40000/50000/60000/70000/80000/90000 不重叠。
- B 的 `random` 是**在同一 trust 集合内随机**，不是“无约束随机动作”；它是对
  world-model score 的负对照。
- B 的 `q_only` 是当前状态 Q，不含 world rollout；`world_full` 是 H=2 模型回报 +
  uncertainty + terminal Q。两者不是同一目标，差异不能全部归因于“世界模型”。
- C 仍然使用 `frozen_diffusion` 采集，因此它检验的是“同一批在线数据 + 不同更新强度”，
  不是“自适应在线采样”。报告里要写清楚。
- 如果只想先做筛选，可把 B 的 `--episodes` 改成 50；但最终报告建议 100。
