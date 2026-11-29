# Diffusion-WorldModel-RL 项目全流程讲解

## 从零理解代码、算法、实验与专有名词

> 面向读者：有 Python / C++ 算法基础，但**没有系统学过深度学习（DL）、强化学习（RL）、世界模型（WM）**。
> 目标：读完后你能回答三个问题：
> 1. 这个项目到底在做什么？
> 2. 每个算法/模块具体是什么、代码在哪里、数据怎么流动？
> 3. 实验结果为什么是这样，哪些结论站得住，哪些还差？

> **Stage7 / 7.1 / 7.2–7.3 更新（2026-11-29）**：第二任务闭环已完成（离线 SAC + ensemble + trust planner，planner_sac 90.6/99%）。DreamerV1-lite 旧实现存在 critic 未训练问题；Stage7.1 修正后，Dreamer+BC prior nominal -156.0，无 BC prior -1297.5，latent BC -143.5。**Dreamer 结果主要来自行为先验，不能归因于有效想象学习**。Stage7.2 的 latent-conditioned diffusion 失败（nominal -596.0）；Stage7.3 的 TD3+BC 作为标准基线达到 -146.4。后文相关表述以本更新为准。

---

## 0. 一句话概括

这个项目想在 **Pendulum（倒立摆）** 这类连续控制任务上，把三样东西接起来：

```text
离线数据（别人/旧策略采好的 (s,a,r,s')）
        ↓
世界模型（学习“做了动作之后环境会怎么变”）
        ↓
扩散策略（学习“在状态 s 下生成动作 a”）
        ↓
规划/安全回退（用世界模型和 Q 值挑动作，危险时退回 SAC）
```

项目最终并没有“超过 SAC”；它真正做成的是一个**可复现的工程原型 + 系统的失效分析 + 一个有效的安全回退机制**。这一点在报告和答辩里要诚实说明。

---

## 1. 先建立最小直觉

### 1.1 强化学习在干什么

想象你在控制一个倒立摆：

- **状态/观测 `s`**：摆杆的角度、角速度。Pendulum 给的是 `[cosθ, sinθ, θ_dot]`，3 个数。
- **动作 `a`**：你施加的扭矩，1 个数，范围 `[-2, 2]`。
- **奖励 `r`**：Pendulum 的奖励是负的，越接近“竖直向上、角速度小”越接近 0；越差越负。
- **回合（episode）**：从初始状态开始，最多 200 步；把每步奖励加起来就是 **回报（return）**。
- **策略（policy）`π(a|s)`**：给定状态，输出动作（或动作分布）。
- **目标**：找到一个策略，让 200 步累计回报尽可能大（也就是尽可能接近 0）。

一个回合的回报：

```text
G = r_0 + r_1 + ... + r_{T-1}
```

Pendulum 的分数都是负数，所以：

- `-143` 比 `-218` 好；
- `-1000` 说明策略已经崩了。

### 1.2 深度学习在干什么

深度学习在这里只是“用神经网络当函数逼近器”：

- 输入一个向量（比如 3 维观测），输出一个向量（比如 1 维动作，或动作的均值/方差）。
- 神经网络的参数通过**损失函数**和**梯度下降**来学习。
- 训练集用来更新参数，验证集用来选 checkpoint，测试集/环境评估用来报告最终结果。

你需要知道的几个词：

| 词 | 直观解释 |
|---|---|
| tensor | 多维数组，PyTorch 里的基本数据 |
| batch | 一次喂给网络的一小批样本 |
| MLP | 多层全连接网络，本项目大部分网络都是 MLP |
| loss | 预测和目标的差距，越小越好 |
| gradient | loss 对参数的导数，用来更新参数 |
| backprop | 反向传播，自动算梯度 |
| epoch/step | 训练轮次/一次参数更新 |
| overfit | 训练集很好、验证集变差 |
| checkpoint | 保存下来的模型权重 |

### 1.3 这个项目的“两条线”

项目里有两条容易混淆的线：

1. **策略线**：SAC、MLP BC、Diffusion BC、Diffusion RL —— 它们直接决定“每一步做什么动作”。
2. **模型线**：世界模型 ensemble、RSSM —— 它们预测“做了动作后状态/奖励怎么变”，用于想象、规划、表征。

策略线是“演员”，模型线是“模拟器”。项目尝试让模拟器帮助演员，但最终发现：**模拟器在推理期（规划）有用，训练期（Q/Imagine）几乎没起作用。**

---

## 2. 深度学习最小必要知识（结合代码）

### 2.1 神经网络就是一个可训练函数

以 `models/behavior_cloning/mlp.py` 为例：

```text
obs (3维)
  → Linear(3, 256) → ReLU
  → Linear(256, 256) → ReLU
  → Linear(256, 1)
  → tanh
  → 动作（归一化到 [-1,1]）
  → 反归一化到 [-2,2]
```

这就是一个 MLP 策略。训练时：

```text
预测动作 = policy(obs)
loss = MSE(预测动作, 数据里的动作)
loss.backward()
optimizer.step()
```

对应代码：`scripts/train_mlp_bc.py`。

### 2.2 为什么要 train/val/test

- **train**：更新参数；
- **val**：选 checkpoint、调超参；
- **test**：只看一次，报告最终结果。

如果拿 test 调参，就是“考试前偷看答案”，结论不可信。项目里 Stage5.1/6.1/6.4 都反复强调“评估 seed 不能拿来调参”。

### 2.3 为什么要 seed

神经网络初始化、数据采样、扩散噪声、环境 reset 都有随机性。只跑一次可能是运气。

项目里：

- **训练 seed**：43/44/45，控制网络初始化、batch 顺序、扩散噪声；
- **环境 reset seed**：比如 60000–60099，控制初始摆角/角速度；
- 同一个训练 seed 下，不同策略用**同一组 reset seed**，叫“配对比较”。

注意：3 个训练 seed × 100 个 episode ≠ 300 次独立实验；100 个 episode 只是同一个模型的 100 次测试。

---

## 3. 强化学习最小必要知识

### 3.1 MDP 与 Q 值

强化学习通常建模成 MDP：

```text
状态 s_t --动作 a_t--> 奖励 r_t, 下一状态 s_{t+1}
```

- **回报** `G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ...`，`γ=0.99` 是折扣因子。
- **Q 值 `Q(s,a)`**：在状态 s 做动作 a，之后按某策略走下去的期望回报。
- **V 值 `V(s)`**：在状态 s 按策略走下去的期望回报。

Q 值可以理解成“动作评分器”。如果 Q 准，选 Q 最大的动作就行；但 Q 是学出来的，可能不准，尤其在数据没覆盖的动作上。

### 3.2 Actor-Critic 与 SAC

SAC（Soft Actor-Critic）是项目里的主基线/教师：

- **Actor**：输出动作分布（高斯），带熵正则，鼓励探索；
- **Critic**：两个 Q 网络 `Q1/Q2`，取最小值抑制高估；
- **Target Q**：Q 的慢更新副本，稳定训练；
- **Alpha**：熵温度，自动调节；
- **Replay Buffer**：存 `(s,a,r,s',done)`，从中采样训练。

Critic 的目标：

```text
y = r + γ (1 - done) ( min(Q1',Q2')(s',a') - α log π(a'|s') )
loss = MSE(Q1(s,a), y) + MSE(Q2(s,a), y)
```

Actor 的目标：

```text
loss = α log π(a|s) - min(Q1(s,a), Q2(s,a))
```

直观理解：

- Critic 学“这个动作值多少”；
- Actor 学“往 Q 高的方向走”，同时保持一定随机性。

代码：`models/sac/agent.py`、`models/hybrid/agent.py`。

### 3.3 离线 RL、在线 RL、BC

- **在线 RL**：智能体自己和环境交互，边采边学。SAC 原版就是。
- **离线 RL**：只用固定数据集学习，不再和环境交互。风险是“数据没覆盖的动作，Q 会乱估”。
- **BC（Behavior Cloning）**：把数据里的 `(s,a)` 当监督学习，直接模仿动作。简单、稳定，但不会超过数据。
- **CQL**：离线 RL 的一种，惩罚“数据外动作”的 Q 值，防止 Q 高估。项目里的 `HybridSACAgent` 是 **CQL-inspired**，不是严格 CQL。
- **IQL / TD3+BC**：其他标准离线 RL 基线；本项目没有完整实现，只在报告里说明。

项目里的 `offline_stable_offline.pt` 是 Stage4.2 的离线稳定 SAC 教师；它既当 SAC 基线，也给 Diffusion 提供 Q/anchor/terminal Q。

### 3.4 为什么“离线”很危险

假设数据里只有“向左打”的动作，Q 网络对“向右打”可能没学过，但 Q 可能因为外推而给出很高的值。策略就会利用这个错误的高 Q，做出数据外动作，真实环境里崩掉。

这就是项目里反复出现的：

- **distribution shift / OOD**：策略跑到数据分布外；
- **Q 高估**：Q 对没见过的动作估太高；
- **trust region**：限制候选动作不要离 Diffusion 原始 proposal 太远；
- **safe fallback**：不确定性高时退回 SAC。

---

## 4. 世界模型（WM）是什么

### 4.1 一句话

世界模型就是学一个“环境模拟器”：

```text
(s_t, a_t) → 预测 s_{t+1}, r_t
```

有了它，就可以“想象”：

```text
s0 --a0--> ŝ1, r̂0 --a1--> ŝ2, r̂1 ...
```

不用真实环境就能评估一条动作序列。问题是：**一步预测准，不代表多步滚动准**；误差会累积。

### 4.2 观测空间 ensemble（项目实际用于 planner 的模型）

代码：`models/stage5/ensemble.py`。

- 5 个独立的 MLP，每个都预测 `next_obs - obs`（残差）和 reward；
- 每个成员用不同的 bootstrap 数据采样训练；
- 5 个成员的预测分歧度（disagreement）当作“不确定性”；
- 输入/输出做归一化；
- Pendulum 的 `cos/sin` 预测后投影回单位圆。

损失：

```text
L = MSE(预测 next_obs, 真实 next_obs) + MSE(预测 reward, 真实 reward)
```

训练：`scripts/stage5_train_model.py`，6000 updates。

为什么用 ensemble：

- 单个模型可能过于自信；
- 多个模型分歧大，说明这个区域数据少/不可靠；
- planner 可以用分歧度惩罚“不可靠的候选”。

### 4.3 潜空间 RSSM（Stage6.5）

代码：`models/stage65/rssm.py`。

RSSM 是 Dreamer 系列常用的世界模型结构，核心是：

```text
h_t = GRU([z_{t-1}, a_{t-1}], h_{t-1})     # 确定性循环状态
q(z_t | h_t, obs_t)                        # 后验：看到观测后推断潜变量
p(z_t | h_t)                               # 先验：没看到观测时预测潜变量
obs_hat_t = Decoder([h_t, z_t])            # 重建观测
r_hat_t = RewardHead([h_t, z_t, a_t])      # 预测奖励
```

损失：

```text
L = MSE(obs_hat, obs) + MSE(r_hat, r) + β * KL(q||p)
```

- `KL(q||p)` 让先验和后验接近，这样才能“没有观测时也能滚动”；
- `β` 从 0 warmup，避免一开始 KL 太强导致 latent 塌缩；
- `free_bits` 防止 KL 变成 0（posterior collapse）；
- 训练数据是长度为 32 的序列，不是单步。

项目最终 v2：`deter=160, latent=32, hidden=256, seq_len=32, 6000 steps`。

结果：

- 1 步 obs MSE 0.0174，40 步 0.1174；
- 比观测 ensemble 差（ensemble 1 步 1e-7），但 latent 线性 probe 状态 R²=0.9998；
- 说明它更适合“提供表征”，不是“替代 ensemble 做精确预测”。

### 4.4 开环 rollout 与误差累积

- **one-step**：只预测下一步；
- **open-loop**：从初始状态开始，动作序列已知，模型自己滚动 H 步，误差会累积；
- **closed-loop**：策略根据模型预测的状态选动作，误差 + 策略误差一起累积，更难。

项目里 Stage3.5/5/6.5 都测了 1/5/10/20/40/80 步误差。结论：Pendulum 上 one-step 很准，但 10–20 步后角速度维度漂移明显。

---

## 5. 扩散模型与扩散策略

### 5.1 扩散模型在干什么

扩散模型是一类生成模型：

- **前向过程**：给真实动作加噪声，逐步变成纯噪声；
- **反向过程**：从纯噪声开始，逐步去噪，生成动作。

训练时：

```text
取真实动作 a0
随机取时间步 t
加噪声得到 a_t
让网络预测“我加进去的噪声 ε”
loss = MSE(ε_hat, ε)
```

采样时：

```text
从 a_T ~ N(0,I) 开始
for t = T-1 ... 0:
    预测噪声 ε
    去噪得到 a_{t-1}
```

项目里 `T=16`，`beta` 从 `1e-4` 到 `2e-2` 线性；动作先归一化到 `[-1,1]`，采样后反归一化到 `[-2,2]`。

代码：`models/diffusion/gaussian_diffusion.py`、`models/diffusion/unet.py`（实际是 MLP denoiser）。

### 5.2 为什么用扩散策略

- 可以表示多模态动作分布（同一状态可能有多个合理动作）；
- 比高斯策略更灵活；
- 但采样有随机性，单次采样方差大；在 Pendulum 这种近确定性任务上，反而不如 MLP BC。

项目 Stage3.5 已经发现：Diffusion BC 的候选集合里经常有接近 SAC 的动作，但单次采样噪声大；需要 Q/规划来“选”。

### 5.3 Diffusion BC

```text
loss = MSE(ε_hat, ε)
```

只模仿数据动作，不学 Q。代码：`scripts/train_policy.py`。

在 Pendulum 上：

- MLP BC：约 -148；
- Diffusion BC：约 -393；
- 说明“生成候选”不等于“选对动作”。

### 5.4 Diffusion RL 的四个损失

代码：`models/stage5/policy.py` 的 `diffusion_rl_loss`。

总损失：

```text
L = 1.0 * L_BC + 0.25 * L_Q + 0.10 * L_Imagine + 0.5 * L_Anchor
```

逐项解释：

1. **L_BC**：扩散去噪损失，保持模仿数据；
2. **L_Q**：用冻结 SAC Critic 给扩散采样动作打分，最大化 `min(Q1,Q2)`；
   - 对动作求梯度，反传过 16 步 DDPM；
3. **L_Imagine**：用世界模型滚动 H=2 步：
   ```text
   G = r0 + γ r1 + γ² * min(Q1,Q2)(s2, π_SAC(s2))
   ```
   再最大化 G；
4. **L_Anchor**：让扩散动作靠近冻结 SAC Actor：
   ```text
   MSE(a_diffusion, a_SAC)
   ```

关键发现（Stage5.1 + Stage6.3-A）：

- Q 梯度只有 BC 的 **1.4%**；
- Imagine 只有 **0.29%**；
- Anchor 有 **11.6%**；
- 去掉 Q/Imagine，性能和 full 一样；去掉 anchor，掉 80–90 分。

结论：**当前训练目标实际上是“BC + SAC actor 蒸馏”，Q/Imagine 没有成为有效信号。**  
原因包括：16 步 DDPM 链太长、损失按 batch std 归一化、权重小、动作裁剪等；不一定是“Q/Imagine 在原理上没用”。

### 5.5 DDIM 与可微 DDPM

- **DDIM**：确定性/少步采样，速度快，但和 Stage3 的 DDPM 执行分布不完全一致；
- **可微 DDPM**：项目最终用 ancestral DDPM 采样，保留梯度，让 Q/Imagine 能反传到策略参数；
- `differentiable_ddpm` 里每步加噪声，梯度穿过整个去噪链；动作最后 `clamp`，饱和时梯度为 0。

---

## 6. 规划、MPC、Trust Region、Safe Fallback

### 6.1 候选动作与打分

代码：`models/stage5/planner.py`。

每个环境步：

1. 用 Diffusion 生成 `K=4` 个候选动作；
2. 对每个候选打分；
3. 选分数最高的执行；
4. 下一步重新生成/打分（MPC，滚动时域控制）。

`world_full` 分数：

```text
候选 a0
→ 世界模型预测 s1, r0
→ 用冻结 SAC Actor 选 a1
→ 世界模型预测 s2, r1
→ 加上 γ² * min(Q1,Q2)(s2, a2)
→ 减去不确定性惩罚
```

其他 score mode：

- `first`：直接选第 0 个候选（负对照）；
- `q_only`：只用当前状态 Q，不滚动；
- `reward_only`：只用模型预测奖励，不加 terminal Q。

Stage6.3-B 结论：

- 无约束 `world_full`：-382，29.7% 回合 < -500；
- 加 trust region：-215，2.7% 回合 < -500；
- trust 内 `world_full` 比 random 高 +40；
- 但 SAC + planner 仍是 -139.9，和 SAC 一样：**planner 不能提升强底座**。

### 6.2 Trust Region

问题：`world_full` 的 argmax 可能选到“模型/Q 都高估”的远端候选，导致崩盘。

做法：

```text
以第 0 个 Diffusion 候选 a0 为锚
只允许 max|a_i - a0| <= δ 的候选参与排序
候选 0 永远保留作为 fallback
```

项目用 `K=4, H=2, δ=1.0`。

直观理解：**不要让规划器离 Diffusion 原始 proposal 太远**；它主要是“砍尾部”，不是“提高中位数”。

### 6.3 Safe Fallback（Stage6.6）

在 planner 选中候选后，看它的 ensemble disagreement：

```text
if uncertainty > 0.002:
    执行冻结 SAC Actor
else:
    执行 planner 选的动作
```

阈值在 dev seeds（121000–121049）上选，final 在 120000–120099 上报告。

结果：

- safe 在 6 个任务上基本等于 SAC；
- 相对 planner 提升 +74/+165/+73/+188/+72/+107；
- 结论：**安全回退消除了 planner 退化，但它是“恢复到 SAC”，不是“超过 SAC”。**

---

## 7. 项目阶段地图（从 Stage1 到 Stage6.7）

### Stage1 — Toy 最小闭环

- 自建 toy 连续环境；
- 跑通“数据 → 世界模型 → 扩散 BC → 评估”；
- 目的：教学/工程闭环，不是科研结论。

### Stage2 — 固定数据与规范评测

- 固定离线数据；
- episode 级 train/val/test；
- MLP BC、Diffusion BC、确定性世界模型；
- 同 reset seed 评估。

### Stage3 — Pendulum + SAC + 离线数据

- 接入 Gymnasium `Pendulum-v1`；
- 训练 SAC（约 50k 环境步）；
- 用 SAC 采 200 episodes / 40k transitions；
- 训练 MLP BC、Diffusion BC；
- 结果：SAC 最强，MLP BC 次之，Diffusion BC 明显弱。

### Stage3.5 — 诊断

- 世界模型 one-step 很准，10–20 步后误差累积；
- 主要漂移维度是角速度；
- Diffusion BC 候选里有好动作，但单次采样方差大；
- 引出“用 Q/规划选候选”的想法。

### Stage4 — 离线→在线混合 SAC

- `offline` / `hybrid` / `online_only` 三种模式；
- BC warmup + CQL-inspired 正则 + 在线微调；
- 发现早期在线微调会崩。

### Stage4.2 — 稳定性诊断

- 5 个变体：baseline、q_norm、critic_delay、actor_anchor、combined；
- q_norm 明显缓解早期退化；
- `offline_stable_offline.pt` 成为后续 SAC 教师。

### Stage5 — 世界模型 + 扩散策略 + trust planner

- 5-member ensemble；
- 可微 DDPM + Q/Imagine/anchor；
- K=4/H=2/δ=1.0 planner；
- 结果：Diffusion RL -264，trust -219，SAC -143；仍不如 SAC。

### Stage5.1 — 损失消融 + 梯度诊断

- Full / No-Q / No-Imagine / Neither；
- Q/Imagine 消融没有稳定下降；
- 梯度：Q 1.4%、Imagine 0.29%、anchor 11.6%；
- 结论：Q/Imagine 很弱。

### Stage6 — 在线世界模型 + 扩散 RL

- 离线热启动 + 2000 步在线；
- SAC/Diffusion/World 都更新；
- 结果：SAC 严重退化（约 -1705），diffusion/planner 也退化。

### Stage6.1 — 保守在线更新

- 冻结教师、低 LR（1e-5）、BC/anchor/CQL；
- 退化被“压住”，但 SAC 只变化 -0.44；
- 结论：是 near-no-op，不是“稳定提升”。

### Stage6.2 — 动作梯度可靠性诊断

- 在世界模型动作梯度 vs 真实有限差分；
- 17.8% 符号错误，但集中在近零梯度；
- false positive=0，oracle regret≈0.001；
- 结论：不支持“梯度校准”作为主创新，后续停止。

### Stage6.3 — A/B/C 归因

- A：训练侧 6 组匹配消融 → anchor 是主因；
- B：规划侧 factorial → trust region 有效，world_full 优于 random，SAC 不受益；
- C：正常 LR 在线更新 → 仍不稳定、无可靠收益。

### Stage6.4 — 任务/数据/评测（模块1）

- Pendulum 名义 + 5 OOD + MountainCar 接口；
- 数据量 100/50/25% + manifest；
- 统一 budget、reset seeds、逐 episode CSV；
- OOD 表：重力 12 最强。

### Stage6.5 — 潜空间世界模型（模块2）

- RSSM：h/z、prior/posterior、decoder/reward、KL；
- v2：H=1 0.0174、H=40 0.1174；
- latent probe 状态 R²=0.9998；
- 预测不如 ensemble，但表征可用。

### Stage6.6 — 安全回退与结项材料

- uncertainty-gated SAC fallback；
- safe≈SAC；OOD/时延；
- 报告/PPT。

### Stage6.7 — 第二任务、latent BC、标准基线

- MountainCar 专家 BC：MLP 89.4，Diffusion 失败；
- latent BC：nominal -143.5，达到 SAC 水平；
- CQL-inspired -152.2；
- 数据量 100/50/25% 无单调收益。

---

## 8. 数据与评测协议

### 8.1 数据怎么来

- 早期用 SAC 行为策略采 200 episodes；
- 每个 episode 200 步，合计约 40,000 transitions；
- 按 episode 划分为 140/30/30（train/val/test），约 28k/6k/6k；
- 不能按 transition 随机划分，否则同一 episode 的相邻帧会泄漏到 train/test。

### 8.2 数据里有什么

`train.npz` 包含：

```text
obs, actions, rewards, next_obs, dones, terminals, timeouts, episode_ids
```

- `dones`：回合结束（终止或截断）；
- `terminals`：真正终止（Pendulum 没有）；
- `timeouts`：时间上限截断，bootstrap 时不能当终止；
- `episode_ids`：用于按 episode 切分/采样序列。

### 8.3 评估怎么做

- 固定一组 reset seed（比如 60000–60099）；
- 每个策略跑同样 100 个 episode；
- 记录每个 episode 的 return；
- 用配对差（同一 reset seed 下 A-B）比较；
- 3 个训练 seed 的均值再取平均；
- 不要用 100 个 episode 当 100 个独立训练样本。

### 8.4 为什么有 OOD

OOD = Out-of-Distribution，分布外。项目里改 Pendulum 的：

- 质量 1.5×；
- 长度 0.8×；
- 重力 12；
- 观测噪声 0.05；
- 动作延迟 1 步。

用同一 checkpoint 直接测，看策略退化。这是“零样本鲁棒性”，不是 OOD 训练。

---

## 9. 代码结构地图

```text
envs/                 环境封装、任务注册、OOD 扰动、数据采集
  task_registry.py    Stage6.4 的 TaskSpec / PerturbedEnv
  wrapper.py          reset/step/collect_transitions
  specs.py            推断 obs/action 维度

models/
  sac/                SAC actor/critic/target
  hybrid/             CQL-inspired / BC warmup / reference anchor
  behavior_cloning/   MLP BC
  diffusion/          DDPM/DDIM、denoiser、采样
  stage5/             ensemble、diffusion RL loss、planner
  stage6/             在线训练核心
  stage61/            保守在线更新
  stage62/            梯度诊断
  stage65/            RSSM
  world_model/        早期确定性 latent 模型（未用于最终）

scripts/
  train_sac.py        SAC 训练
  train_mlp_bc.py     MLP BC
  train_policy.py     Diffusion BC
  stage5_*.py         世界模型/扩散 RL/评估/诊断
  stage51_*.py        损失消融/梯度
  stage6/61/62/63/64/65/66/67_*.py

configs/              所有 YAML 超参
slurm/                集群任务脚本
tests/                回归测试
runs/                 训练日志、评估 CSV、分析结果
checkpoints/          模型权重
docs/results/         结项结果快照
```

### 9.1 一次评估的数据流

以 `scripts/stage64_evaluate.py` 为例：

```text
读取 task 配置
→ make_task_env()
→ 加载 policy（SAC/MLP/Diffusion/Planner/latent）
→ for episode:
     reset(seed)
     while not done:
         action = policy(obs)
         obs, r, done = env.step(action)
     record return
→ 写 episodes.csv + summary.json
```

### 9.2 一次训练的数据流

以 `scripts/stage5_train_diffusion.py` 为例：

```text
加载 train.npz
→ 加载冻结 SAC 教师、世界模型
→ 加载 Diffusion BC 初始化
→ for step in 1..4000:
     采样 batch
     loss = diffusion_rl_loss(...)
     backward/step
→ 保存 checkpoint + 日志
```

---

## 10. 关键结果怎么读

### 10.1 Pendulum 主表（60000–60099，3 seeds，100 episodes）

| policy | mean return |
|---|---:|
| SAC | **-143.3** |
| Diffusion BC | -393.2 |
| Diffusion RL | -264.4 |
| WM + trust planner | -218.7 |

读法：

- 负数越大越差；
- SAC 最强；
- Diffusion RL 比 BC 好，但仍不如 SAC；
- planner 把 Diffusion 拉近 SAC，但没有超过。

### 10.2 归因（Stage6.3-A）

| variant | Diffusion RL | WM + trust |
|---|---:|---:|
| full | -264.0 | -234.1 |
| bc_only | -367.8 | -324.9 |
| anchor_only | **-260.8** | **-235.4** |
| no_anchor | -351.0 | -314.0 |
| no_q | -261.0 | -236.6 |
| no_imagine | -266.9 | -241.9 |

读法：`anchor_only ≈ full`，`bc_only`/`no_anchor` 明显差 → **anchor 是主因**。

### 10.3 规划（Stage6.3-B）

- trust 对 diffusion/world_full：+167.7；
- world_full vs random under trust：+40.3；
- trust 对 SAC：+0.2（没影响）；
- 结论：trust 降尾部；world_full 在 trust 内有用；planner 不能提升 SAC。

### 10.4 OOD（Stage6.4）

| task | SAC | MLP BC | Diffusion RL | Planner |
|---|---:|---:|---:|---:|
| nominal | -144.3 | -148.4 | -236.5 | -219.9 |
| mass 1.5 | -191.2 | -217.3 | -384.2 | -349.7 |
| length 0.8 | -126.7 | -128.7 | -298.1 | -191.8 |
| gravity 12 | -181.6 | -790.9 | -538.2 | -373.8 |
| noise 0.05 | -145.1 | -149.1 | -237.7 | -218.3 |
| delay 1 | -149.9 | -152.9 | -263.0 | -260.1 |

重力 12 是最强 OOD；MLP BC 直接崩到 -791；SAC 仍 -182。

### 10.5 安全回退（Stage6.6）

- dev 选 `safe_0.002`；
- final safe 六个任务与 SAC 基本重合；
- 相对 planner +74/+165/+73/+188/+72/+107；
- 结论：安全回退是“恢复 SAC”，不是“超过 SAC”。

### 10.6 RSSM（Stage6.5）

| quality | H=1 | H=40 |
|---|---:|---:|
| quality_100 | 0.0174 | 0.1174 |
| quality_050 | 0.0282 | 0.0687 |
| quality_025 | 0.0250 | 0.1362 |
| ensemble | 1.4e-7 | 0.0547 |

- 预测精度：ensemble 最好；
- 表征：latent probe 状态 R²=0.9998；
- 数据量：不单调，seed 方差大。

### 10.7 第二任务（Stage6.7）

| policy | mean | success |
|---|---:|---:|
| 专家 heuristic | 88.9 | 100% |
| MLP BC | **89.4** | **100%** |
| Diffusion BC | -41.1 | 0% |
| Diffusion BC DDIM | -9.9 | 0% |

结论：MountainCar 上 MLP BC 足够，Diffusion BC 失败；扩散策略需要 value/planning 选择。

### 10.8 Latent BC（Stage6.7）

| task | latent BC | SAC |
|---|---:|---:|
| nominal | **-143.5** | -144.3 |
| mass 1.5 | -236.9 | -191.2 |
| length 0.8 | -131.9 | -126.7 |
| gravity 12 | -370.9 | -181.6 |
| noise 0.05 | -144.2 | -145.1 |
| delay 1 | -145.4 | -149.9 |

结论：latent BC 在 nominal/noise/delay 达到 SAC；mass/gravity 仍退化。

---

## 11. 专有名词表

| 缩写/术语 | 英文 | 一句话解释 |
|---|---|---|
| RL | Reinforcement Learning | 通过与环境交互/离线数据学习策略 |
| DL | Deep Learning | 用神经网络做函数逼近 |
| WM | World Model | 学习环境动力学，预测下一状态/奖励 |
| MDP | Markov Decision Process | 状态、动作、奖励、转移的建模框架 |
| policy | 策略 | 给定状态输出动作/动作分布 |
| actor | 演员 | 策略网络 |
| critic | 评论家 | Q 值网络 |
| Q | Action-value | 在状态 s 做动作 a 的期望回报 |
| V | State-value | 在状态 s 的期望回报 |
| return | 回报 | 一个 episode 的累计奖励 |
| episode | 回合 | 从 reset 到 done 的一段轨迹 |
| horizon | 时域 | episode 最大步数/规划步数 |
| BC | Behavior Cloning | 监督学习模仿动作 |
| SAC | Soft Actor-Critic | 熵正则的 off-policy actor-critic |
| CQL | Conservative Q-Learning | 惩罚数据外动作 Q 的离线 RL |
| IQL | Implicit Q-Learning | 另一种离线 RL 基线 |
| TD3+BC | TD3 + BC | 离线 RL 基线 |
| Diffusion-QL | Diffusion + Q-learning | 扩散策略 + Q 的离线 RL |
| DDPM | Denoising Diffusion Probabilistic Model | 扩散模型 |
| DDIM | Denoising Diffusion Implicit Model | 确定性/少步采样 |
| denoiser | 去噪网络 | 预测噪声的 MLP/UNet |
| epsilon | ε | 扩散中加的噪声 |
| beta / alpha_bar | β / ᾱ | 扩散噪声调度 |
| sampler | 采样器 | 从噪声生成动作的过程 |
| ensemble | 集成 | 多个模型一起预测 |
| bootstrap | 自助采样 | 每个成员用不同数据子集 |
| uncertainty | 不确定性 | 这里用 ensemble 分歧度近似 |
| RSSM | Recurrent State-Space Model | 循环+随机潜变量的世界模型 |
| latent | 潜变量 | 低维隐藏表示 |
| posterior | 后验 | 看到观测后推断的 z 分布 |
| prior | 先验 | 没看到观测时预测的 z 分布 |
| KL | Kullback-Leibler divergence | 两个分布的差异 |
| free bits | 自由比特 | 允许 KL 小于阈值，防塌缩 |
| reconstruction | 重建 | 从 latent 解码回观测 |
| open-loop | 开环 | 不用真实反馈，模型自己滚 |
| closed-loop | 闭环 | 策略根据模型预测选动作 |
| MPC | Model Predictive Control | 每步重新规划，执行第一步 |
| planner | 规划器 | 用模型/Q 给候选动作打分 |
| trust region | 信任域 | 限制候选动作偏移 |
| fallback | 回退 | 风险高时换用安全策略 |
| OOD | Out-of-Distribution | 分布外数据/环境 |
| distribution shift | 分布偏移 | 训练/测试分布不同 |
| offline RL | 离线强化学习 | 只用固定数据 |
| online RL | 在线强化学习 | 边交互边学习 |
| replay buffer | 经验池 | 存 transitions 供采样 |
| target network | 目标网络 | Q 的慢更新副本 |
| entropy | 熵 | 策略随机性 |
| alpha | α | SAC 熵温度 |
| seed | 随机种子 | 控制随机性 |
| checkpoint | 检查点 | 保存的模型权重 |
| config | 配置 | YAML 超参 |
| Slurm | 集群调度器 | 提交 GPU/CPU 作业 |
| L40 | NVIDIA L40 | 项目使用的 GPU |
| paired comparison | 配对比较 | 同一 reset seed 下比较策略 |
| CI | Confidence Interval | 置信区间 |
| tail risk | 尾部风险 | 极差回合的概率 |
| probe | 探针 | 用线性模型检查 latent 信息 |
| R² | 决定系数 | 回归拟合优度，1 最好 |

---

## 12. 从零上手路线

### 第 1 天：跑通评测，不训练

```bash
cd ~/workspace/Diffusion-WorldModel-RL
python -m pytest -q tests/test_stage5.py
python scripts/stage5_smoke.py
```

- 先看 `runs/stage5/evaluation_episodes.csv`；
- 用 pandas 读 CSV，算每个 policy 的 mean/median；
- 理解 `return` 为什么是负数。

### 第 2 天：读 SAC

- 读 `models/sac/agent.py` 的 `update`；
- 读 `scripts/train_sac.py` 的训练循环；
- 自己改一个超参（比如 hidden_dim），跑 1k 步 smoke，看日志。

### 第 3 天：读 BC / Diffusion

- 读 `models/behavior_cloning/mlp.py`；
- 读 `models/diffusion/gaussian_diffusion.py` 的 `training_loss/sample`；
- 读 `scripts/train_policy.py`；
- 理解“加噪-预测噪声-去噪”的流程。

### 第 4 天：读世界模型

- 读 `models/stage5/ensemble.py`；
- 读 `scripts/stage5_train_model.py`；
- 看 `runs/stage5/world_model_open_loop.csv`，理解误差累积。

### 第 5 天：读 planner

- 读 `models/stage5/planner.py` 的 `propose/select`；
- 理解 K/H/δ/score_mode；
- 跑 `stage5_evaluate.py`，比较 K=1 vs K=4。

### 第 6 天：读 RSSM

- 读 `models/stage65/rssm.py` 的 `observe_step/imagine_step/rollout_prior`；
- 读 `scripts/stage65_train.py` 的序列采样；
- 看 `docs/results/stage65/` 的开环曲线。

### 第 7 天：读归因

- 读 `docs/results/stage63/` 的 A/B/C 表；
- 理解“anchor 是主因”“Q/Imagine 很弱”；
- 自己算一下梯度比例。

---

## 13. 常见问题 FAQ

### Q1：为什么 Diffusion 不如 MLP BC？

Pendulum 数据由 SAC 行为策略采集，动作分布相对单峰；MLP BC 直接回归均值，已经够好。Diffusion 每次采样有随机性，单次动作方差大；没有好的 Q/规划选择时，反而不如 MLP。

### Q2：为什么世界模型 one-step 很准，规划还是不行？

一步准 ≠ 多步准。开环 10–20 步后角速度漂移；规划器还会主动选“模型觉得好”的动作，放大模型误差。加上 Q 高估，就会出现“模型分数高、真实回报差”。

### Q3：为什么 Q/Imagine 训练没有用？

Stage5.1/6.3-A 测到 Q 梯度只有 BC 的 1.4%、Imagine 0.29%；anchor 有 11.6%。所以训练目标实际上被 BC/anchor 主导。原因可能是 16 步 DDPM 链太长、损失归一化、权重小、动作裁剪；不一定是 Q/Imagine 本身没用。

### Q4：为什么 anchor 这么重要？

Anchor 是 `MSE(a_diffusion, a_SAC)`，相当于把 SAC actor 的动作蒸馏进 Diffusion。SAC 是强教师，所以这个项直接把策略拉向 SAC；去掉它，Diffusion 就退回较弱的 BC。

### Q5：为什么 safe fallback 等于 SAC？

因为不确定性高时直接执行 SAC；不确定性低时 planner 选的动作往往也接近 SAC。最终 safe 的行为主要由 SAC 决定，所以分数与 SAC 基本重合。

### Q6：为什么重力 12 这么难？

重力变了，最优动作/动力学变了；MLP BC 只见过原始重力，直接失效；SAC 有闭环反馈，仍能撑住；Diffusion/planner 依赖模型/Q，退化更大。

### Q7：为什么 RSSM 预测不如 ensemble？

Ensemble 直接在观测空间拟合残差，Pendulum 动力学简单，5 个 MLP 就能做到 1e-7；RSSM 有 latent bottleneck、随机采样、KL 约束，预测精度自然差。它的价值是 latent 表征和 prior rollout，不是预测 SOTA。

### Q8：为什么 MountainCar Diffusion 失败？

专家是 bang-bang（±1）双模态动作；Diffusion 单样本/均值/DDIM 都没有稳定选对模式；没有 Q/规划做选择。MLP BC 在状态里看到速度方向，能直接回归正确符号，所以成功。

### Q9：这个项目到底有什么创新？

诚实地说：

- 工程闭环 + 统一评测/OOD 协议；
- 对“Q/Imagine 训练项很弱、anchor 主导”的系统归因；
- trust-region 规划降尾部；
- uncertainty fallback 恢复 SAC 安全性；
- 轻量 RSSM + latent BC 的可复现实现；
- 第二任务/标准基线的对照。

这不是“新算法超过 SAC”，而是“实证/工程型”贡献。

### Q10：如果要继续做论文，最该补什么？

- D4RL 多任务；
- IQL/TD3+BC/Diffusion-QL 标准基线；
- 让 Q/Imagine 真正有梯度的机制（gradient balancing）；
- 第二任务的 SAC/世界模型/planner 闭环；
- 真实时延/部署。

---

## 14. 项目现状与边界

### 已经完成

- 任务/数据/评测协议；
- 观测 ensemble + 潜空间 RSSM；
- SAC/MLP BC/Diffusion BC/Diffusion RL；
- trust-region planner；
- uncertainty fallback；
- OOD/latency；
- 第二任务专家 BC；
- latent BC；
- CQL-inspired 基线；
- 数据量消融；
- 报告/PPT/代码/结果。

### 仍不足

- Dreamer 是 V1-lite；Stage7.1 修正 critic 后结果主要来自行为先验，不能证明想象学习有效；
- Diffusion 没有用 RSSM latent 做想象训练；
- MountainCar 已有 SAC/世界模型/planner 闭环，但 Diffusion 分支失败；
- CQL 是 CQL-inspired，不是严格 CQL；
- 没有 IQL/TD3+BC；
- 没有 D4RL/MuJoCo/真实机器人；
- 数据量曲线不单调；
- 最终没有超过 SAC。

### 答辩建议

- 强调“可复现原型 + 系统失效分析 + 安全回退”；
- 不要声称“超过 SAC”；
- 不要声称“完整 Dreamer”；
- 不要声称“Diffusion 一定更好”；
- 把第二任务 Diffusion 失败作为“边界/负结果”讲，反而显得可信。

---

## 15. 附录：常用命令

```bash
# 环境检查
python scripts/check_env.py --env Pendulum-v1

# SAC
python scripts/train_sac.py --config configs/sac_pendulum.yaml

# 数据
python scripts/collect_dataset.py --config configs/dataset_pendulum.yaml

# 世界模型 / Diffusion
python scripts/stage5_train_model.py --config configs/stage5_pendulum.yaml
python scripts/stage5_train_diffusion.py --config configs/stage5_pendulum.yaml

# 评估
python scripts/stage5_evaluate.py --config configs/stage5_pendulum.yaml --episodes 50

# Stage6.4 任务/数据/评测
python scripts/stage64_build_data.py --task all
python scripts/stage64_evaluate.py --tasks pendulum --policies sac,diffusion_rl,planner --device cpu

# Stage6.5 RSSM
python scripts/stage65_make_configs_v2.py
python scripts/stage65_train.py --config configs/stage65_rssm_v2_quality_100_s43.yaml --device cpu
python scripts/stage65_evaluate.py --checkpoint checkpoints/stage65_v2/rssm_quality_100_s43.pt \
  --test-data data/stage64/pendulum/quality_100/test.npz --windows 100 --horizon 40 --device cpu

# Stage6.6 安全回退
python scripts/stage66_safe_planner.py --tasks pendulum,pendulum_mass15,pendulum_gravity12 \
  --seeds 43 --episodes 100 --seed-start 120000 --thresholds 0.002 --device cpu

# Stage6.7 第二任务 / latent BC
python scripts/stage67_build_mountaincar_expert.py
python scripts/stage67_make_configs.py
python scripts/stage67_latent_bc.py --train-latents runs/stage65_v2/latents/quality_100/s43_train_state.npz \
  --test-latents runs/stage65_v2/latents/quality_100/s43_test_state.npz \
  --out checkpoints/stage67/latent_bc_s43.pt --seed 43 --steps 8000 --device cpu
```

> 注意：正式实验脚本大多“存在即拒绝覆盖”；重跑请用新的输出目录/配置，不要删除旧结果。
