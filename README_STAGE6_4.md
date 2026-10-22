# Stage6.4 — 任务-数据-评测模块（任务书研究路线模块 1）

本阶段对应项目书研究路线的第 1 个模块：

> 负责连续控制任务选择、离线数据组织、少量在线交互注入方式，以及统一训练预算与评测标准的实现，
> 保证不同算法组件在同一标准下可对比、可复现。

Stage6.4 不训练新算法，只把“任务、数据、预算、评测”固定下来，并对现有 Pendulum 策略做一次
**OOD 评测**；同时接入第二个连续控制任务 `MountainCarContinuous-v0` 的数据/评测接口。

---

## 1. 任务选择

统一定义在 `envs/task_registry.py`：

| task | env | 类型 | 用途 |
|---|---|---|---|
| `pendulum` | `Pendulum-v1` | 名义任务 | 主任务 |
| `pendulum_mass15` | `Pendulum-v1`, `m=1.5` | OOD 动力学 | 质量变化 |
| `pendulum_length08` | `Pendulum-v1`, `l=0.8` | OOD 动力学 | 长度变化 |
| `pendulum_gravity12` | `Pendulum-v1`, `g=12.0` | OOD 动力学 | 重力变化 |
| `pendulum_noise005` | `Pendulum-v1` + obs noise 0.05 | OOD 观测 | 传感器噪声 |
| `pendulum_delay1` | `Pendulum-v1` + 1-step delay | OOD 执行 | 动作延迟 |
| `mountaincar` | `MountainCarContinuous-v0` | 第二任务 | 任务接口/数据脚手架 |

所有 OOD 任务使用同一组 reset seeds（`120000..`），MountainCar 使用 `130000..`；
同一 task 内不同 policy 的 reset seed 完全一致，便于配对比较。

---

## 2. 离线数据组织

`scripts/stage64_build_data.py` 生成：

```text
data/stage64/pendulum/quality_100/{train,val,test}.npz  # 原始 140 个 train episodes
data/stage64/pendulum/quality_050/{train,val,test}.npz  # 70 个 train episodes
data/stage64/pendulum/quality_025/{train,val,test}.npz  # 35 个 train episodes
data/stage64/mountaincar/{train,val,test}.npz           # 120 个 random episodes
data/stage64/**/manifest.json                           # 计数、seed、SHA256、episode ids
```

- Pendulum 的 val/test **保持不变**，只对 train 的 episode 做确定性下采样；
  因此 `quality_050/025` 可以直接用来做“数据量—性能”曲线，而不会污染验证/测试。
- MountainCar 是 **random-policy 低质量数据**，只用于验证第二任务的接口，不作为
  “强离线数据”或 SOTA 结果。
- 所有 manifest 都记录源文件 SHA256、episode 数、transition 数、随机种子。

```bash
python scripts/stage64_build_data.py --task all --mountaincar-episodes 120
```

---

## 3. 少量在线交互预算

`configs/stage64_budget.yaml` 是协议级预算：

```yaml
online_steps: 2000
offline_updates: 4000
eval_episodes: 50
seeds: [43, 44, 45]
planner: {candidates: 4, horizon: 2, trust_radius: 1.0}
```

`utils/online_budget.py` 提供 `InteractionBudget`，超过预算会抛 `BudgetExceeded`。
`scripts/stage64_check_budget.py` 审计 Stage6.1/6.3 的历史 summary：

```bash
python scripts/stage64_check_budget.py
# -> runs/stage64/analysis/budget_check.csv
```

当前审计结果：15 个 Stage6.1/6.3 run 都是 `2000` 新增环境步，未超预算。

---

## 4. 统一评测

`scripts/stage64_evaluate.py` 对同一 task 的所有 policy 使用同一组 reset seeds、同一
action clipping、同一 episode 预算，输出逐 episode CSV 与 summary：

```bash
# 单任务
python scripts/stage64_evaluate.py \
  --tasks pendulum --policies random,zero,heuristic,mlp_bc,sac,diffusion_bc,diffusion_rl,planner \
  --seeds 43,44,45 --episodes 50 --device cpu

# 全任务 + OOD
python scripts/stage64_evaluate.py \
  --tasks pendulum,pendulum_mass15,pendulum_length08,pendulum_gravity12,pendulum_noise005,pendulum_delay1,mountaincar \
  --policies random,zero,heuristic,mlp_bc,sac,diffusion_bc,diffusion_rl,planner \
  --seeds 43,44,45 --episodes 50 --device cpu
```

支持的政策：

- `random` / `zero`：负对照；
- `heuristic`：Pendulum PD 控制器；
- `mlp_bc`：Stage3 MLP BC；
- `sac`：Stage4/5 的 offline-stable SAC；
- `diffusion_bc` / `diffusion_rl`：Stage3/Stage5 diffusion；
- `planner`：Stage5 trust-region world-model planner。

MountainCar 目前只支持 `random` / `zero`；这是任务/数据接口脚手架，不是完整算法结果。

输出：

```text
runs/stage64/eval/{task}/{policy}/s{seed}/episodes.csv
runs/stage64/eval/{task}/{policy}/s{seed}/summary.json
runs/stage64/analysis/{summary.csv,ood_degradation.csv,README.md}
```

汇总：

```bash
python scripts/stage64_aggregate.py
```

---

## 5. Slurm

```bash
# CPU 评估：7 个任务并行，每个任务内部串行 8 个 policy × 3 seeds × 50 episodes
sbatch slurm/stage64_eval_cpu.sbatch
```

脚本不含 `#SBATCH --mem`；使用 `--nodelist=hepnode0`，不占用 GPU 队列。

---

## 6. 结果快照（50 episodes × 3 seeds）

| task | SAC | MLP BC | Diffusion RL | Trust planner | Diffusion BC |
|---|---:|---:|---:|---:|---:|
| `pendulum` | -144.3 | -148.4 | -236.5 | -219.9 | -382.7 |
| `pendulum_mass15` | -191.2 | -217.3 | -384.2 | -349.7 | -602.6 |
| `pendulum_length08` | -126.7 | -128.7 | -298.1 | -191.8 | -541.1 |
| `pendulum_gravity12` | -181.6 | -790.9 | -538.2 | -373.8 | -755.7 |
| `pendulum_noise005` | -145.1 | -149.1 | -237.7 | -218.3 | -391.0 |
| `pendulum_delay1` | -149.9 | -152.9 | -263.0 | -260.1 | -427.1 |
| `mountaincar` | — | — | — | — | — |

观察：

- **重力变化是最强 OOD**：MLP BC 从 -148 掉到 -791；diffusion/planner 也大幅退化；
- 质量/长度变化对 SAC/MLP 较温和，但对 diffusion 很大；
- 观测噪声 0.05 影响很小，说明当前策略对这个扰动不敏感；
- 动作延迟 1 步影响中等；
- trust planner 在 nominal、mass、length、gravity、noise 上都优于 Diffusion RL，
  但在 delay 上没有收益；除 length 外仍明显弱于 SAC；
- MountainCar 只有 random/zero 脚手架 baseline，success rate 为 0，不能用于算法结论。

完整表在 `runs/stage64/analysis/summary.csv` 与 `ood_degradation.csv`。

---

## 7. 结果解释边界

- Pendulum 的 OOD 结果是**同一 checkpoint 的零样本迁移**，不是 OOD 训练；
- 没有重训 SAC/BC/diffusion 的 OOD 版本；
- `quality_050/025` 只是数据清单，**没有**对应的重训结果；
- MountainCar 只有 random/zero baseline，不能据此评价算法；
- 这是模块 1（任务/数据/评测）的完成，不是“跨任务泛化”或“新算法”完成；
- `pendulum_gravity12` 对 MLP BC 这类单模态策略非常不友好，这本身是 OOD 评测的有效信号，
  但不能直接外推到 MuJoCo/真实系统。

---

## 8. 快速检查

```bash
python -m pytest -q tests/test_stage64.py
python scripts/stage64_check_budget.py
python scripts/stage64_aggregate.py
```
