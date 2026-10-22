# Stage6.5 — 潜空间世界模型（任务书研究路线模块 2）

本阶段对应项目书研究路线的第 2 个模块：

> 完成表征学习与动力学建模，在潜空间形成可滚动预测的环境模型，并提供稳定训练所需的损失函数、
> 交互逻辑与策略更新等模块，输出可用于下游控制的潜变量表征。

Stage6.5 实现的是一个 **轻量 RSSM**（recurrent state-space model），不是完整 DreamerV3：

- 确定性 recurrent state `h_t`（GRU）；
- 随机潜变量 `z_t`，posterior `q(z_t | h_t, obs_t)` 与 prior `p(z_t | h_t)`；
- decoder、reward head；
- KL balancing / free bits / KL warmup；
- prior-only 多步 rollout；
- posterior latent 导出，供下游 policy/planner 使用。

---

## 1. 模型与损失

```text
h_t = GRU([z_{t-1}, a_{t-1}], h_{t-1})
q(z_t | h_t, obs_t) = Normal(mu_q, sigma_q)
p(z_t | h_t)       = Normal(mu_p, sigma_p)
z_t ~ q(...)       (training)
obs_hat_t = Decoder([h_t, z_t])
r_hat_t   = RewardHead([h_t, z_t, a_t])
```

损失：

```text
L = MSE(obs_hat, obs) + MSE(r_hat, r) + beta * mean(clamp(KL(q||p), min=free_bits))
```

- `beta` 从 0 线性 warmup 到目标值（默认 0.05）；
- `free_bits=0.02`，避免 posterior 过早塌缩到 prior；
- 观测/动作/奖励使用训练集统计量归一化；
- 梯度裁剪 10.0；
- 按验证集 sequence loss 选 best checkpoint。

代码：`models/stage65/rssm.py`。

---

## 2. 数据与训练配置

使用 Stage6.4 的数据组织：

```text
data/stage64/pendulum/quality_100/{train,val,test}.npz   # 140 train episodes
data/stage64/pendulum/quality_050/{train,val,test}.npz   # 70 train episodes
data/stage64/pendulum/quality_025/{train,val,test}.npz   # 35 train episodes
```

v2 配置（9 个：3 个数据量 × 3 个训练 seed）：

```text
deter_dim=160, latent_dim=32, hidden_dim=256
seq_len=32, batch_size=64, steps=6000, lr=8e-4
beta=0.05, free_bits=0.02, kl_warmup=500
```

v1 pilot（latent_dim=16, steps=3000）在 omega 维度明显欠拟合；v2 是最终版本。
v1 的结果保留作“容量/训练步数”消融，不作为主结果。

生成配置：

```bash
python scripts/stage65_make_configs_v2.py
```

训练：

```bash
sbatch slurm/stage65_train_v2_cpu.sbatch
```

输出：

```text
runs/stage65_v2/{quality}/s{seed}/training.csv
runs/stage65_v2/{quality}/s{seed}/summary.json
checkpoints/stage65_v2/rssm_{quality}_s{seed}.pt
```

---

## 3. 评测

`scripts/stage65_evaluate.py` 在**同一组 test windows** 上比较：

- RSSM prior-only rollout；
- 观测空间 ensemble（仅 `quality_100`，因为 ensemble 是在原始 train 上训练的）；
- H = 1 / 5 / 10 / 20 / 40 的 obs MSE、reward MSE。

```bash
sbatch slurm/stage65_eval_v2_cpu.sbatch
python scripts/stage65_aggregate.py --root runs/stage65_v2/eval --out runs/stage65_v2/analysis
```

输出：

```text
runs/stage65_v2/eval/{quality}/s{seed}/metrics.csv
runs/stage65_v2/analysis/summary.csv
runs/stage65_v2/analysis/README.md
```

---

## 4. 潜变量导出与线性 probe

```bash
python scripts/stage65_export_latents.py \
  --checkpoint checkpoints/stage65_v2/rssm_quality_100_s43.pt \
  --data data/stage64/pendulum/quality_100/train.npz \
  --out runs/stage65_v2/latents/quality_100/s43_train.npz

python scripts/stage65_export_latents.py \
  --checkpoint checkpoints/stage65_v2/rssm_quality_100_s43.pt \
  --data data/stage64/pendulum/quality_100/test.npz \
  --out runs/stage65_v2/latents/quality_100/s43_test.npz

python scripts/stage65_probe.py \
  --train-latents runs/stage65_v2/latents/quality_100/s43_train.npz \
  --test-latents runs/stage65_v2/latents/quality_100/s43_test.npz \
  --out runs/stage65_v2/probe/quality_100_s43.json
```

`latents.npz` 包含 `latent`、`obs`、`actions`、`rewards`、`episode_ids`；
下游 policy/planner 可以直接用 `latent` 作为条件，不需要重新编码。

---

## 5. 结果

### 5.1 开环预测（100 test windows，3 seeds，均值）

| quality | H=1 | H=5 | H=10 | H=20 | H=40 |
|---|---:|---:|---:|---:|---:|
| `quality_100` RSSM | 0.0174 | 0.0178 | 0.0173 | 0.0706 | 0.1174 |
| `quality_050` RSSM | 0.0282 | 0.0224 | 0.0178 | **0.0420** | **0.0687** |
| `quality_025` RSSM | 0.0250 | 0.0231 | 0.0229 | 0.0885 | 0.1362 |
| `quality_100` ensemble | **1.4e-7** | **1.3e-6** | **4.8e-6** | **5.5e-5** | **0.0547** |

观察：

- v2 相比 v1（H=1 0.0886、H=40 0.2143）明显改善：**1-step 0.0174、40-step 0.1174**；
- 观测空间 ensemble 在 Pendulum 上仍然远更准（它没有 latent bottleneck，且专门拟合 obs dynamics）；
- 数据量 050/025 的 open-loop 结果**不单调**：050 在 H=20/40 最好，100 反而被 s44 的退化拉高；
  这说明当前 RSSM 的 seed 方差/优化仍是主要因素，不能据此声称“数据越多越好”；
- RSSM 的价值是**潜空间 + prior rollout + 下游接口**，不是“预测精度全面超过 ensemble”。

### 5.2 潜变量线性 probe（quality_100，s43）

`latent = concat(h, z_mean)`，在 test 上做 ridge 回归：

| target | R² |
|---|---:|
| observation `[cos, sin, omega]` | **0.9998** |
| reward | **0.9984** |
| action | 0.6201 |

解释：

- 物理状态和奖励几乎线性可解码，说明 latent 确实保留了控制相关信息；
- action 的 R² 较低是预期的：数据由随机 SAC 行为策略采集，同一状态下动作本身有较大熵；
- 下游 policy/planner 可以直接使用 `latent`（192 维 = 160 deter + 32 z），
  也可以只用 `deter`（160 维）；`z_mean` 单独使用时信息较弱（存在 posterior collapse 倾向）。

### 5.3 v1 vs v2 的容量消融

| model | H=1 obs MSE (3 seeds) | H=40 obs MSE (3 seeds) | val loss (s43) |
|---|---:|---:|---:|
| v1 (latent 16, 3000 steps) | 0.0886 | 0.2143 | 0.0455 |
| v2 (latent 32, 6000 steps) | **0.0174** | **0.1174** | **0.0095** |

v1 的欠拟合主要在 omega 维度；v2 通过更大 latent/deter、更长序列和更多训练步数解决。
这不是“RSSM 一定比 ensemble 好”，而是“v1 的容量/训练预算不够”。

---

## 6. 模块 2 完成度

| 任务书要求 | 状态 | 证据 |
|---|---|---|
| 表征学习 | 完成 | RSSM encoder/posterior/prior；latent 导出 |
| 动力学建模 | 完成 | recurrent prior + decoder/reward；多步 rollout |
| 潜空间可滚动预测 | 完成 | `rollout_prior`；H=1..40 开环评测 |
| 稳定训练损失 | 完成 | KL warmup/free bits、验证集 early stop、梯度裁剪 |
| 与下游控制的接口 | 完成（接口/表征） | latent `.npz` + probe；策略训练属于模块 3 |
| 交互逻辑 | 完成（模型接口） | `observe_step` / `imagine_step` / `rollout_prior` |
| 策略更新 | 不属于模块 2 | 由模块 3/4 使用 latent 训练 policy |

---

## 7. 边界

- 这是 **轻量 RSSM**，不是 DreamerV3：没有 symlog/two-hot、critic、actor-critic imagination training；
- 只在 Pendulum 上训练；MountainCar 的 latent 模型尚未训练；
- 观测空间 ensemble 在 Pendulum 上仍然更准（Pendulum 动力学简单、ensemble 无 bottleneck）；
  RSSM 的价值是**潜空间表征 + prior rollout**，不是“预测精度全面超过 ensemble”；
- 数据量 050/025 的结果只说明“当前 recipe 下的数据效率”，不代表跨任务结论；
- 下游策略/规划器的实际收益应由模块 3/4 验证，不能由 latent probe 代替。
