# 基于世界模型的扩散式强化学习算法

## 结项技术报告

**项目类型：** 大学生创新训练项目  
**项目负责人：** 周家琦  
**项目成员：** 张祎博、王毅恒、郭亮  
**指导教师：** 郝义学  
**实施周期：** 2026.1.1 – 2027.1.1  
**报告日期：** 2026.10.22

---

## 摘要

本项目围绕“离线为主、少量在线交互、实时推理”的连续控制需求，构建了“任务—数据—评测—世界模型—扩散策略—规划/安全回退”的完整原型。系统包含：

1. 统一的 Pendulum 名义任务、5 个 OOD 扰动任务与 MountainCarContinuous 第二任务接口；
2. 观测空间 bootstrap ensemble 与潜空间 RSSM 两类世界模型；
3. SAC、Diffusion BC、Q/Imagine/anchor 扩散 RL、trust-region 世界模型规划器；
4. 风险感知的安全回退机制；
5. 完整的多种子、配对 seed、OOD、开环预测与推理时延评测。

核心结论是诚实的：在 Pendulum 上，SAC 仍是最强策略；扩散策略和世界模型规划不能超过 SAC；训练期的 Q/Imagine 项没有成为有效学习信号，真正起作用的是对 SAC actor 的 anchor 蒸馏；trust-region 规划能显著降低扩散策略的灾难性尾部，风险感知回退则能把规划器恢复到 SAC 水平。项目形成了可复现的代码、数据协议、实验表和负结果分析，达到结项/答辩的可交付程度；但距离 CCF-A/B 级新算法成果仍有差距。

---

## 1. 项目目标与完成情况

项目书提出四项研究内容：

| 研究内容 | 完成情况 | 说明 |
|---|---|---|
| 1. 离线-在线混合框架 | **完成** | 数据切分、SAC/BC/世界模型/扩散训练、Replay、2000 步在线微调、q_norm、独立评测 |
| 2. 世界模型强化学习基线 | **基本完成** | 观测空间 ensemble + MPC；新增潜空间 RSSM；未实现完整 Dreamer actor-critic |
| 3. 基于扩散模型的强化学习策略 | **完成原型** | DDPM/DDIM、Diffusion BC/RL、Q/Imagine/anchor、trust-region planner |
| 4. 泛化与稳定性改进 | **完成可验证的安全改进** | OOD 基准 + trust-region + 风险感知回退；不是“超过 SAC”的性能改进 |

研究路线五个模块：

| 模块 | 状态 |
|---|---|
| 1. 任务-数据-评测 | **完成** |
| 2. 世界模型学习 | **完成**（ensemble + RSSM） |
| 3. 策略学习与控制 | **完成**（SAC、离线→在线、q_norm） |
| 4. 扩散动作生成 | **完成**（BC/RL/planner） |
| 5. 失效诊断与改进 | **完成**（OOD、归因、安全回退） |

---

## 2. 系统总览

```text
Stage6.4 任务/数据/评测
  ├─ Pendulum nominal + 5 OOD
  ├─ MountainCarContinuous 第二任务接口
  ├─ 数据量 100%/50%/25% + manifest
  └─ 统一 budget / reset seeds / 逐 episode CSV

Stage6.5 世界模型
  ├─ 观测空间 5-member bootstrap ensemble
  └─ 潜空间 RSSM: h_t, z_t, prior/posterior, decoder, reward head

Stage5/6.3 策略
  ├─ SAC / offline-to-online / q_norm
  ├─ Diffusion BC / Diffusion RL
  └─ anchor 蒸馏 + Q/Imagine（归因显示 Q/Imagine 很弱）

Stage5/6.6 规划与安全
  ├─ trust-region world-model planner
  └─ uncertainty-gated SAC fallback
```

---

## 3. 任务、数据与评测协议（模块 1）

- 任务：`Pendulum-v1` 名义任务；OOD：质量 1.5×、长度 0.8×、重力 12、观测噪声 0.05、动作延迟 1 步；第二任务：`MountainCarContinuous-v0`。
- 数据：episode 级 train/val/test；Pendulum 数据量 140/70/35 个 train episodes；MountainCar 120 个 random episodes（仅接口脚手架）。
- 预算：离线 4000 updates、在线 2000 环境步、评估 50–100 episodes、3 个训练 seed；规划 K=4、H=2、δ=1.0。
- 评测：同一 task 下所有 policy 使用同一组 reset seeds；逐 episode CSV；配对 delta；OOD 退化表。
- 结果：Stage6.1/6.3 的 15 个在线 run 全部为 2000 新环境步，未超预算。

---

## 4. 世界模型（模块 2）

### 4.1 观测空间 ensemble

5 个 bootstrap residual dynamics 成员，预测 next_obs、reward 和成员分歧度；在 Pendulum 上 one-step next_obs MSE 约 1e-7，20 步开环约 1e-4–1e-3。它是当前 planner 实际使用的模型。

### 4.2 潜空间 RSSM

轻量 RSSM：

```text
h_t = GRU([z_{t-1}, a_{t-1}], h_{t-1})
q(z_t | h_t, obs_t), p(z_t | h_t)
obs_hat_t = Decoder([h_t, z_t]); r_hat_t = RewardHead([h_t, z_t, a_t])
L = MSE(obs) + MSE(reward) + beta * clamp(KL(q||p), free_bits)
```

最终 v2 配置：deter 160、latent 32、seq_len 32、6000 steps；3 个数据量 × 3 seeds。

| model | H=1 | H=5 | H=10 | H=20 | H=40 |
|---|---:|---:|---:|---:|---:|
| RSSM quality_100 | 0.0174 | 0.0178 | 0.0173 | 0.0706 | 0.1174 |
| RSSM quality_050 | 0.0282 | 0.0224 | 0.0178 | **0.0420** | **0.0687** |
| RSSM quality_025 | 0.0250 | 0.0231 | 0.0229 | 0.0885 | 0.1362 |
| obs ensemble | **1.4e-7** | **1.3e-6** | **4.8e-6** | **5.5e-5** | **0.0547** |

潜变量 `latent = concat(h, z_mean)` 在 test 上的线性 probe：

| target | R² |
|---|---:|
| observation | **0.9998** |
| reward | **0.9984** |
| action | 0.6201 |

结论：RSSM 的预测精度不如观测 ensemble（latent bottleneck + 随机性），但潜变量几乎线性保留物理状态与奖励，可作为下游 policy/planner 的条件；`z_mean` 单独信息较弱，表征主要由 `h` 承载。

![RSSM 开环预测](docs/results/figures/fig_rssm.png)

---

## 5. 扩散策略、规划与在线微调

### 5.1 基线（60000–60099，3 seeds，100 episodes）

| policy | mean return |
|---|---:|
| SAC | **-143.3** |
| Diffusion BC | -393.2 |
| Diffusion RL | -264.4 |
| WM + trust planner | -218.7 |

### 5.2 训练损失归因（Stage6.3-A，匹配复训）

| variant | Diffusion RL | WM + trust |
|---|---:|---:|
| full_retrain | -264.0 | -234.1 |
| bc_only | -367.8 | -324.9 |
| anchor_only | **-260.8** | **-235.4** |
| no_anchor | -351.0 | -314.0 |
| no_q | -261.0 | -236.6 |
| no_imagine | -266.9 | -241.9 |

结论：**anchor 是必要且几乎充分的**；去掉 anchor 掉 80–87 分；只留 anchor 与 full 相同；Q/Imagine 没有可测收益。Stage5.1 的梯度比例（Q 1.4%、Imagine 0.29%、anchor 11.6%）解释了这一点。

![训练归因](docs/results/figures/fig_attribution.png)

### 5.3 规划器 factorial（Stage6.3-B）

| comparison | delta | 95% CI |
|---|---:|---:|
| trust on diffusion/world_full | **+167.7** | [+123.3, +212.0] |
| world_full vs random under trust | **+40.3** | [+5.4, +75.2] |
| world_full vs q_only under trust | **+158.2** | [+117.3, +199.1] |
| world_full vs reward_only under trust | **+118.9** | [+58.8, +179.0] |
| trust on SAC/world_full | +0.2 | [+0.2, +0.2] |

结论：trust region 是主稳定器，主要降低灾难性尾部（< -500 从 30% 降到 3%）；在 trust 集合内，world_full 分数优于 random/Q-only/reward-only；但规划器不能提升强 SAC 底座。

### 5.4 在线微调（Stage6.3-C）

| metric | q_norm 正常 LR | Stage6.1 1e-5 |
|---|---:|---:|
| SAC final - source | **-91.4** | -0.4 |
| Diffusion final - warmstart | -1.2 | -4.3 |
| Planner final - source | -4.1 | +9.9 |

结论：Stage6.1 的“稳定”是 near-no-op；正常 LR 确实会更新，但一个 seed 的 SAC 从 -151 掉到 -402，在线数据没有可靠正收益。

---

## 6. OOD 与安全回退（模块 5）

### 6.1 OOD 基准（50 episodes × 3 seeds）

| task | SAC | MLP BC | Diffusion RL | Trust planner |
|---|---:|---:|---:|---:|
| nominal | **-144.3** | -148.4 | -236.5 | -219.9 |
| mass 1.5 | **-191.2** | -217.3 | -384.2 | -349.7 |
| length 0.8 | **-126.7** | -128.7 | -298.1 | -191.8 |
| gravity 12 | **-181.6** | -790.9 | -538.2 | -373.8 |
| noise 0.05 | **-145.1** | -149.1 | -237.7 | -218.3 |
| delay 1 | **-149.9** | -152.9 | -263.0 | -260.1 |

重力变化是最强 OOD；观测噪声影响很小；动作延迟中等。

### 6.2 风险感知回退

在 planner 选中候选的 ensemble disagreement 超过阈值时，执行冻结 SAC actor。阈值在 dev seeds 121000–121049 上选择，最终在 120000–120099 上报告。

Dev 选择：`safe_0.002`，OOD mean **-177.1**（SAC -177.3，planner -310.9），fallback 20.1%。

最终（100 episodes × 3 seeds）：

| task | planner | SAC | safe_0.002 |
|---|---:|---:|---:|
| nominal | -219.5 | -145.6 | **-145.6** |
| mass 1.5 | -360.1 | -195.2 | **-195.3** |
| length 0.8 | -197.8 | -124.8 | **-124.9** |
| gravity 12 | -357.4 | -169.5 | **-169.2** |
| noise 0.05 | -218.2 | -146.2 | **-146.0** |
| delay 1 | -257.9 | -151.4 | **-150.8** |

Safe vs planner：+73.9 / +164.8 / +72.9 / +188.2 / +72.2 / +107.1；Safe vs SAC：约 0。  
结论：**回退机制消除了 planner 的退化，把策略恢复到 SAC 水平；它是安全改进，不是超过 SAC 的性能改进。**

![OOD 与安全回退](docs/results/figures/fig_ood.png)

### 6.3 推理时延（CPU，batch=1，100 次）

| policy | median ms |
|---|---:|
| SAC | 0.18 |
| MLP BC | 0.09 |
| Diffusion BC/RL | 3.35 |
| Trust planner | 6.90 |
| Safe fallback | 7.10 |

Pendulum 控制周期为 50 ms（20 Hz），7.1 ms/action 满足实时控制；GPU 上会更快，但本报告只声称 CPU 结果。

![推理时延](docs/results/figures/fig_latency.png)

### 6.4 第二任务：MountainCarContinuous 专家 BC

为了回答“结论能否离开 Pendulum”，用 bang-bang 能量泵控制器采集 100 个专家 episode（平均回报 88.9，全部到达目标），episode 级切分后训练 MLP BC 与 Diffusion BC（3 seeds × 50 episodes）：

| policy | mean return | median | success（≥85） |
|---|---:|---:|---:|
| 专家 heuristic | 88.9 | 89.1 | 100% |
| MLP BC | **89.4** | **89.6** | **100%** |
| Diffusion BC（单样本） | -41.1 | -80.0 | 0% |
| Diffusion BC（DDIM） | -9.9 | -9.9 | 0% |
| Diffusion BC（mean-of-8） | -14.3 | -14.3 | 0% |
| random | -33.2 | -33.2 | 0% |
| zero | 0.0 | 0.0 | 0% |

结论：**在近确定性、双模态的专家数据上，MLP BC 足够；Diffusion BC 反而失败。** 这是对“扩散策略一定更好”的明确反例，也说明扩散策略需要 value/planning 选择，而不是单独做 BC。

### 6.5 潜空间策略与标准基线

用 Stage6.5 RSSM 的 `h+z` 训练 MLP BC（latent BC），在线评估时用 RSSM posterior 逐步编码：

| task | latent BC（val 选择） | SAC | MLP BC |
|---|---:|---:|---:|
| nominal | **-143.5** | -144.3 | -148.4 |
| mass 1.5 | -246.8 | **-191.2** | -217.3 |
| length 0.8 | -133.8 | **-126.7** | -128.7 |
| gravity 12 | -312.8 | **-181.6** | -790.9 |
| noise 0.05 | **-144.0** | -145.1 | -149.1 |
| delay 1 | **-145.6** | -149.9 | -152.9 |

结论：**latent BC 在 nominal/noise/delay 上达到 SAC 水平**，证明 RSSM 表征确实可用于下游控制；但 mass/gravity OOD 仍明显退化。  
**注：该表为 Stage7.1 修正结果；模型选择使用 val，test 独立。旧版用 test 选模型，已废弃。**

标准基线：CQL-inspired offline SAC（6000 offline updates，3 seeds）回报 **-152.2**；SAC -144.3。  
数据量消融（anchor-only diffusion）：quality_100 -260.8/-235.4；quality_050 -274.3/-252.5；quality_025 -267.3/-242.2。**数据量没有单调收益**，与 RSSM 的结论一致。

### 6.6 DreamerV1-lite：潜空间想象 actor-critic

选择 **V1** 而不是 V2/V3：Stage6.5 已经是连续高斯 RSSM，V1 的 latent imagination + value baseline 改造成本最低；V2 的离散 latent/KL balancing、V3 的 symlog/two-hot 对 Pendulum 是过度工程。

实现：Stage6.5 预训练 RSSM 冻结 + latent BC 行为先验初始化 actor + 1500 步 latent imagination actor-critic（REINFORCE + value baseline + BC 正则）。

**重要更正：** 旧实现 `imagine_rollout` 在 `torch.no_grad()` 内计算 value，导致 `critic_loss.requires_grad == False`，critic 完全没有训练；因此旧版 nominal -144.2 不能作为“想象学习有效”的证据。Stage7.1 已修正，并在 EPIC A100 上重跑 3 seeds。修正后结果：

| task | Dreamer + BC prior | Dreamer 无 BC prior | latent BC |
|---|---:|---:|---:|
| nominal | **-156.0 ± 21.1** | -1297.5 ± 74.2 | **-143.5** |
| mass 1.5 | -240.0 ± 22.8 | -1267.8 ± 55.8 | -246.8 |
| length 0.8 | -134.7 ± 20.5 | -1346.3 ± 152.4 | -133.8 |
| gravity 12 | -569.0 ± 297.8 | -1317.6 ± 105.6 | -312.8 |
| noise 0.05 | -155.5 ± 19.3 | -1297.6 ± 73.9 | -144.0 |
| delay 1 | -158.8 ± 21.6 | -1301.5 ± 71.3 | -145.6 |

结论：修正 critic 后，Dreamer + BC prior 的 nominal 为 **-156.0**，差于 latent BC **-143.5**；去掉 BC prior 后崩到 **-1297.5**。因此，**当前 Dreamer 结果主要来自行为先验，而不是有效的 latent imagination actor-critic**；没有证据支持想象学习带来正收益。

### 6.7 第二任务闭环：离线 SAC + ensemble + trust planner

MountainCar 专家数据上训练 CQL-inspired 离线 SAC（6000 updates），再训练 5-member ensemble 世界模型（6000 steps），最后用 trust-region planner（K=8, H=3, δ=0.25）评估（3 seeds × 50 episodes）：

| policy | mean | success |
|---|---:|---:|
| 专家 heuristic | 88.9 | 100% |
| 离线 SAC | **90.8** | **100%** |
| MLP BC | 89.4 | 100% |
| Diffusion BC | -43.7 | 0% |
| WM + SAC planner | **90.6** | **99%** |
| WM + Diffusion planner | -9.8 | 0% |

结论：**第二任务现在有完整闭环**；planner_sac 与 SAC 基本持平（90.6 vs 90.8），说明规划器在强底座上不退化；Diffusion BC/Planner 失败，说明扩散策略需要 value/planning 选择，且近确定性双模态数据上 MLP BC 更合适。

### 6.8 潜空间扩散融合（Stage7.2）

把 diffusion 的条件从原始观测换成 Stage6.5 RSSM 的 `h+z`，训练 latent-conditioned diffusion BC，并在评估时用 posterior 在线编码（3 seeds × 100 episodes）：

| task | latent diffusion | latent BC | obs Diffusion BC | SAC |
|---|---:|---:|---:|---:|
| nominal | -596.0 | **-143.5** | -393.2 | **-143.3** |
| mass 1.5 | -814.2 | **-246.8** | — | **-191.2** |
| length 0.8 | -747.1 | **-133.8** | — | **-126.7** |
| gravity 12 | -958.9 | **-312.8** | — | **-181.6** |
| noise 0.05 | -612.3 | **-144.0** | — | **-145.1** |
| delay 1 | -634.6 | **-145.6** | — | **-149.9** |

结论：**潜空间条件本身没有形成有效融合**；latent diffusion 比 latent BC 和 obs Diffusion BC 都差。扩散只给候选，缺少 value/planning 选择；latent 条件维度高、采样方差大。  
诊断：s44 上用 SAC Q 对 K=8 候选做 Q-filter，nominal 反而 -1165.8（单 seed 诊断，未作为正式 3-seed 结果），说明当前 Q 对 latent-diffusion 候选外推不可靠。

### 6.9 标准基线：TD3+BC（Stage7.3）

3 seeds × 100 episodes：

| task | TD3+BC | SAC | MLP BC |
|---|---:|---:|---:|
| nominal | **-146.4** | -143.3 | -148.4 |
| mass 1.5 | **-199.3** | -191.2 | -217.3 |
| length 0.8 | **-123.5** | -126.7 | -128.7 |
| gravity 12 | **-226.0** | -181.6 | -790.9 |
| noise 0.05 | **-147.2** | -145.1 | -149.1 |
| delay 1 | **-149.8** | -149.9 | -152.9 |

结论：TD3+BC 是强而稳定的标准离线 RL 基线；nominal 仅比 SAC 差约 3 分，重力 OOD 远好于 MLP BC。它补上了“标准基线”的一项，但不改变“没有超过 SAC”的主结论。

---

## 7. 结论

1. 完成了“任务/数据/评测—世界模型—扩散策略—规划—安全回退”的完整可复现原型。
2. 在 Pendulum 上，SAC 仍是最强；扩散策略/世界模型规划不能超过 SAC，只能在不同程度上接近它。
3. 训练期 Q/Imagine 没有成为有效信号；anchor 蒸馏是扩散策略提升的主因。这是重要的负结果，避免了继续包装无效机制。
4. trust-region 规划显著降低扩散策略的尾部失败；风险感知回退进一步把 planner 恢复到 SAC 水平。
5. 潜空间 RSSM 提供了可用的 latent 表征（状态/奖励 probe R²≈0.999），但预测精度不如观测 ensemble；latent BC 在 nominal 上达到 SAC 水平（-143.5 vs -144.3），说明表征可用于下游控制，但 OOD 仍退化。
6. DreamerV1-lite 的旧实现存在 critic 未训练问题；Stage7.1 修正后，Dreamer + BC prior nominal -156.0，无 BC prior -1297.5，latent BC -143.5。**当前结果主要来自行为先验，不能归因于有效的想象学习**。
7. 第二任务 MountainCar 已有完整闭环：离线 SAC 90.8、WM+SAC planner 90.6（99% success）；MLP BC 89.4；Diffusion BC/Planner 失败。扩散策略不是“自动更好”，需要 value/planning 选择。
8. 标准基线 CQL-inspired offline SAC 为 -152.2；TD3+BC 为 -146.4，接近 SAC；数据量 50%/25% 没有单调收益。
9. latent-conditioned diffusion（RSSM `h+z`）nominal -596.0，比 latent BC 和 obs Diffusion BC 都差；单纯换条件不构成有效融合。
10. 项目达到结项/答辩的可交付程度；但“新算法超过 SAC”或 CCF-A/B 级贡献尚未成立。

---

## 8. 局限与后续

- Pendulum 及 OOD 变体系统验证；MountainCar 已补离线 SAC + ensemble + planner 闭环，但 Diffusion 分支失败。
- Dreamer 是 **V1-lite**：预训练 Stage6.5 RSSM + latent BC 行为先验，不是从零训练世界模型，也不是完整 V2/V3（离散 latent、symlog/two-hot、KL balancing 未实现）；Stage7.1 修正 critic 后仍无证据表明 imagination 带来正收益。
- 在线微调没有可靠正收益；Stage6.1 的稳定是低 LR 的 no-op。
- Diffusion BC 在 MountainCar 上失败；说明扩散策略需要 value/planning 选择，不能单独做 BC。
- CQL 是 CQL-inspired 实现，不是严格 CQL；已补 TD3+BC，但没有 IQL。
- latent-conditioned diffusion 失败：单纯把条件换成 RSSM latent 不构成有效融合，仍需 value/planning 或联合训练。
- 数据量 50%/25% 没有单调收益，当前数据效率结论仍受 seed 方差影响。
- 没有真实机器人、MuJoCo/D4RL、多维动作任务或跨任务泛化实验。
- 后续工作：DreamerV2/V3、从零训练 Dreamer、D4RL 多任务、IQL、多维动作任务、真实时延/部署。

---

## 9. 复现与交付

代码分支：

```text
stage6.2-gradient-diagnostics    # Stage6.2 梯度诊断
stage6.3-attribution             # A/B/C 归因
stage6.4-task-data-eval          # 模块1
stage6.5-latent-world-model      # 模块2
stage6.6-safe-planner-final      # 模块5 + 结项报告
stage6.7-second-task-latent      # 第二任务 + latent BC + 标准基线
stage7-dreamer-mc-closed-loop    # DreamerV1-lite + MountainCar 闭环
stage7.1-corrected-experiments   # critic 修复 + latent BC val/test 修正
stage7.2-7.3-fusion-baselines    # latent diffusion + TD3+BC
```

关键命令：

```bash
python scripts/stage64_build_data.py --task all
python scripts/stage65_make_configs_v2.py
python scripts/stage65_train.py --config configs/stage65_rssm_v2_quality_100_s43.yaml --device cpu
python scripts/stage65_evaluate.py --checkpoint checkpoints/stage65_v2/rssm_quality_100_s43.pt \
  --test-data data/stage64/pendulum/quality_100/test.npz --windows 100 --horizon 40
python scripts/stage66_safe_planner.py --tasks pendulum,pendulum_mass15,pendulum_length08,pendulum_gravity12,pendulum_noise005,pendulum_delay1 \
  --seeds 43,44,45 --episodes 100 --seed-start 120000 --thresholds 0.002
python scripts/stage66_latency.py --device cpu --repeats 100
python scripts/stage67_build_mountaincar_expert.py
python scripts/stage67_make_configs.py
python scripts/stage67_latent_bc.py --train-latents runs/stage65_v2/latents/quality_100/s43_train_state.npz \
  --test-latents runs/stage65_v2/latents/quality_100/s43_test_state.npz \
  --out checkpoints/stage67/latent_bc_s43.pt --seed 43 --steps 8000 --device cpu
python scripts/stage67_latent_eval.py --tasks pendulum,pendulum_mass15,pendulum_length08,pendulum_gravity12,pendulum_noise005,pendulum_delay1 \
  --seeds 43,44,45 --episodes 100 --device cpu
python scripts/stage68_make_dreamer_configs.py
python scripts/stage68_train_dreamer.py --config configs/stage68_dreamer_s43.yaml --device cuda
python scripts/stage68_eval_dreamer.py --seeds 43,44,45 --episodes 100 --device cpu
python scripts/stage68_make_mc_configs.py
python scripts/train_hybrid.py --mode offline --config configs/stage68_mc_sac_s43.yaml \
  --seed 43 --run-name mc_sac_s43 --offline-updates 6000 --warmup-updates 1000 --device cuda
python scripts/stage5_train_model.py --config configs/stage68_mc_world_s43.yaml --device cuda
python scripts/stage68_eval_mc.py --seeds 43,44,45 --episodes 50 --planner-trust 0.25 --device cpu
# Stage7.1 corrected (EPIC A100): see README_STAGE7_1_CORRECTED.md / slurm/epic
python scripts/stage71_make_configs.py
python scripts/stage67_latent_bc.py --train-latents ... --val-latents ... --test-latents ... \
  --out checkpoints/stage71/latent_bc_val_s43.pt --seed 43 --device cuda
# Stage7.2/7.3 (hep0)
python scripts/stage72_make_configs.py
python scripts/stage72_train_latent_diffusion.py --config configs/stage72_latent_diffusion_s43.yaml --device cpu
python scripts/stage72_eval_latent_diffusion.py --seeds 43,44,45 --episodes 100 --device cpu
python scripts/stage73_make_configs.py
python scripts/stage73_train_td3bc.py --config configs/stage73_td3bc_s43.yaml --device cpu
```

结果与图表：

```text
docs/results/stage62/   # 梯度诊断
docs/results/stage63/   # 归因
docs/results/stage64/   # 任务/数据/OOD
docs/results/stage65/   # RSSM
docs/results/stage66/   # 安全回退/时延
docs/results/stage67/   # 第二任务 + latent BC + 标准基线
docs/results/stage68/   # DreamerV1-lite + MountainCar 闭环
docs/results/stage71/   # Stage7.1 critic/val-test 修正实验
docs/results/stage72/   # latent-conditioned diffusion
docs/results/stage73/   # TD3+BC
docs/results/figures/   # 报告图
```

所有 checkpoint、原始 runs 保留在远程 `checkpoints/`、`runs/`，不进入 Git。
