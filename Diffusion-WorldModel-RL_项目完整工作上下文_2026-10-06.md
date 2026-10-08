# Diffusion-WorldModel-RL 项目完整工作上下文 / AI 对话迁移档案

> 更新时间：2026-10-06  
> 用途：上传本文件到新 AI 对话，作为本项目当前状态的完整上下文。  
> 规则：最新用户实际运行结果优先；本文件中标为“待确认”的内容不要当成已完成事实。

---

## 0. 给新 AI 的核心指令

项目名称：

**基于世界模型的扩散式强化学习算法研究**

这是华中科技大学计算机相关专业的大创项目。

当前已经完成：

- Toy 连续控制最小闭环；
- 固定 offline dataset；
- train/val/test 按 episode 划分；
- deterministic latent World Model；
- MLP Behavior Cloning；
- Diffusion Behavior Cloning；
- Pendulum-v1；
- SAC 在线强化学习 baseline；
- SAC 生成的 40000-transition Pendulum 离线数据集；
- World Model one-step / multi-step rollout evaluation；
- World Model 分维度与 Pendulum 物理约束诊断；
- Diffusion BC single-sample / mean-of-K / best-of-K / within-state variance 诊断。

当前**还没有**完成：

- TD3+BC；
- IQL；
- Diffusion-QL；
- 真正的 World Model + Diffusion + RL 融合训练；
- 完整 Dreamer RSSM；
- uncertainty-aware / adaptive rollout；
- 论文级标准 benchmark 和完整 ablation。

暂定下一阶段：

```text
Stage 4A: TD3+BC
Stage 4B: IQL
Stage 4C: Diffusion-QL
Stage 5 : World Model imagined rollout + Offline RL / Diffusion RL
Stage 6 : 根据实验决定
         A. World Model uncertainty / adaptive rollout
         B. Diffusion candidate + Q/value guidance
```

当前不要把 Stage3.5 观察直接包装成论文创新；它们目前属于实验发现和研究假设。

---

# 1. 用户背景

- 目前大三；
- Computer Science / 智能科学与技术相关背景；
- Python 不熟练；
- C++ 熟悉；
- 有算法竞赛经历；
- 学过传统机器学习；
- 没有系统学习过深度学习；
- 没有系统学习过强化学习；
- World Model 目前处于入门阶段；
- 希望在保研前尽可能形成科研成果；
- 希望评估项目是否具有 CCF C / B / A 论文潜力；
- 更适合“做项目同时补理论”的路线；
- 不希望一次性把所有 RL / DL / World Model 内容全部讲完；
- 适合每次推进一个小阶段，同时解释对应理论。

---

# 2. 大创申报书定位

项目：

**基于世界模型的扩散式强化学习算法研究**

申报书主要研究目标：

1. 构建有限交互成本下的算法评价体系；
2. 实现基于世界模型的强化学习算法基线；
3. 设计并实现基于世界模型的扩散强化学习算法；
4. 针对典型失效场景探索算法改进。

项目强调：

- 离线数据主导；
- 少量在线交互；
- 实时推理；
- world model 动力学先验；
- diffusion action distribution；
- 长时滚动误差；
- 分布外泛化；
- 稳定耦合。

申报书中的创新表述目前主要是工程/研究框架层面的创新，真正论文级算法创新需要后续通过实验形成。

---

# 3. GitHub / 本地仓库

GitHub：

```text
https://github.com/MrZhou-1234/Diffusion-WorldModel-RL.git
```

本地：

```text
D:\code\Diffusion-WorldModel-RL
```

当前 Python 环境：

```text
(rl_env)
```

Python 3.10 是项目推荐版本。

---

# 4. Git 分支

目前项目按阶段划分：

```text
main
 ├── stage2-upgrade
 ├── stage3-continuous-control
 └── stage3.5-diagnostics
```

含义：

```text
main
  ↓
Stage 1: 教学型最小原型

stage2-upgrade
  ↓
固定数据 + train/val/test + rollout evaluation
+ MLP BC + unified policy comparison

stage3-continuous-control
  ↓
Pendulum-v1 + SAC + offline dataset

stage3.5-diagnostics
  ↓
World Model diagnostics
+ Diffusion diagnostics
```

Git 注意事项：

每次新分支第一次推送：

```powershell
git push --set-upstream origin <branch>
```

之后：

```powershell
git push
```

之前 `stage3.5-diagnostics` 曾出现无 upstream 报错；是否最终成功建立远程 upstream，在最后确认记录中没有明确的成功回显，不应假设。

---

# 5. Stage1：教学型最小闭环

最初项目被设计成“教学型最小闭环”，目的是先不安装 MuJoCo/D4RL，也能理解：

```text
offline data
→ world model
→ diffusion action generation
→ evaluation
```

初始模块：

```text
envs/
models/world_model/
models/diffusion/
scripts/
configs/
utils/
```

最初 World Model 不是完整 RSSM。

最初 Diffusion 不是 RL，只是 behavior cloning。

---

# 6. Stage2：固定数据和实验规范化

Stage2 的目标：

> 把“能运行”的教学型代码升级为“可以可信做实验”的研究原型。

完成：

- 固定 offline dataset；
- train/val/test；
- 按 episode 切分，避免同一 trajectory 跨集合；
- World Model 使用固定数据；
- MLP BC 使用固定数据；
- Diffusion BC 使用固定数据；
- validation loss；
- best validation checkpoint；
- World Model multi-step rollout；
- Random / Heuristic / MLP / Diffusion unified comparison；
- episode-level paired evaluation。

新增/修改过的典型文件：

```text
configs/dataset_config.yaml
configs/mlp_bc_config.yaml
utils/dataset.py
scripts/collect_dataset.py
scripts/evaluate_world_model.py
scripts/evaluate_policy.py
scripts/train_mlp_bc.py
```

---

# 7. 当前 World Model 的真实性质

当前不要叫它“完整 Dreamer RSSM”。

准确叫法：

**deterministic latent dynamics world model**

核心：

```text
s_t
 ↓
Encoder
 ↓
z_t
 ├────────→ Decoder → reconstructed s_t
 │
 └ + a_t
      ↓
  Dynamics MLP
      ↓
    z_t+1
      ├──→ Reward model
      └──→ Decoder → predicted s_t+1
```

近似：

\[
z_t=E(s_t)
\]

\[
\hat z_{t+1}=f_\theta(z_t,a_t)
\]

\[
\hat r_t=g_\theta(\hat z_{t+1})
\]

\[
\hat s_{t+1}=D(\hat z_{t+1})
\]

当前没有完整 RSSM 的：

- recurrent deterministic hidden state；
- stochastic latent；
- prior；
- posterior；
- KL loss。

---

# 8. 当前 Diffusion 的真实性质

当前是：

**Diffusion Behavior Cloning**

不是 Diffusion RL。

训练类似：

\[
a_t
=
\sqrt{\bar\alpha_t}a_0+
\sqrt{1-\bar\alpha_t}\epsilon
\]

网络预测：

\[
\epsilon_\theta(a_t,t,s)
\]

loss：

\[
L_{\text{diff}}
=
\|\epsilon-\epsilon_\theta\|^2
\]

当前没有：

- Q；
- V；
- Bellman target；
- policy improvement；
- RL reward objective。

当前 toy action_dim=1，因此 `unet.py` 实际上使用 Conditional MLP denoiser，不是真正复杂 U-Net。

---

# 9. Pendulum-v1 环境

Stage3 从 Toy 迁移到：

```text
Pendulum-v1
```

Observation：

```text
[cos(theta), sin(theta), theta_dot]
```

Action：

```text
1维 torque
range = [-2, 2]
```

实现上：

- action bounds 从 `env.action_space.low/high` 获取；
- Diffusion 内部可将 action 归一化到 [-1,1]；
- 评估时映射回环境 action range；
- `terminated` 与 `truncated/timeout` 分开记录。

不要使用 Toy heuristic：

```text
2.2 * (target-position) - 0.7*velocity
```

去解释 Pendulum，因为 Pendulum observation 语义完全不同。

---

# 10. Stage3 SAC

SAC 已经实现并训练成功。

主要内容：

```text
Actor / Squashed Gaussian Policy
Double Q Critics
Target Q
Automatic Entropy Temperature
Replay Buffer
Soft Target Update
```

训练配置曾使用：

```yaml
total_steps: 50000
batch_size: 256
```

---

# 11. SAC Best / Last 结果

best checkpoint：

```text
checkpoints/sac_pendulum.pt
checkpoint_step = 35000
```

last：

```text
checkpoints/sac_pendulum_last.pt
checkpoint_step = 50000
```

一次 20 episode best evaluation：

```text
mean = -136.613
std  = 65.612
```

50 个相同 seed 独立测试：

### best @35k

```text
mean   ≈ -141.12
median ≈ -122.24
std    ≈ 84.25
best   ≈ -0.50
worst  ≈ -349.67
```

### last @50k

```text
mean   ≈ -152.19
median ≈ -133.85
std    ≈ 82.87
best   ≈ -13.60
worst  ≈ -358.66
```

paired：

```text
50 / 50 个相同 seed：
best 全部优于 last

last - best 平均差值 ≈ -11.07
相关系数 ≈ 0.99993
```

结论：

**后续 offline dataset 使用 best checkpoint：**

```text
checkpoints/sac_pendulum.pt
```

不要使用 last 作为当前主行为策略。

---

# 12. Pendulum Offline Dataset

执行：

```powershell
python scripts/collect_dataset.py --config configs/dataset_pendulum.yaml
```

生成：

```text
data/pendulum/train.npz
data/pendulum/val.npz
data/pendulum/test.npz
```

总：

```text
200 episodes
40000 transitions
```

切分：

```text
train: 140 episodes / 28000 transitions
val:    30 episodes /  6000 transitions
test:   30 episodes /  6000 transitions
```

所有 episode 都是 200 steps：

\[
200\times200=40000
\]

terminals / timeouts：

```text
train: terminals=0, timeouts=140
val:   terminals=0, timeouts=30
test:  terminals=0, timeouts=30
```

这表示 Pendulum 主要是 timeout 截断，不应把 timeout 当真正 terminal。

---

# 13. Offline Dataset return 分布

执行：

```powershell
python scripts/analyze_dataset.py --dataset-dir data/pendulum --output runs/pendulum_dataset_returns.csv
```

结果：

```text
train:
mean   = -142.594
std    =  82.365
median = -121.778
min    = -364.828
max    =   -0.156

val:
mean   = -175.209
std    =  91.389
median = -125.258
min    = -362.686
max    =   -0.202

test:
mean   = -160.420
std    =  71.649
median = -124.918
min    = -333.161
max    =   -2.489

all:
mean   = -150.160
std    =  83.196
median = -123.033
min    = -364.828
max    =   -0.156
```

文件：

```text
runs/pendulum_dataset_returns.csv
```

数据质量是混合的：

```text
接近最优
普通
较差
```

这是后续 Offline RL 很有价值的第一版数据。

---

# 14. Stage3 policy results

统一 50 same-seed evaluation：

```text
policy          mean return       std

random          -1250.216       289.873
heuristic       -1222.091       208.632
mlp              -159.156        85.598
diffusion        -481.614       269.232
sac              -152.480        81.317
```

结论：

## SAC

```text
-152.480
```

作为在线 RL / data-collection policy 正常。

## MLP BC

```text
-159.156
```

几乎复制 SAC：

```text
MLP - SAC ≈ -6.676
```

这是非常好的 BC baseline。

## Diffusion BC

```text
-481.614
```

明显弱于 MLP / SAC，但明显优于 random。

因此：

> diffusion 已经学到有效控制，但行为克隆质量明显低于 MLP。

## Heuristic

```text
-1222
```

在 Pendulum 上几乎与 random 类似。

原因是原 heuristic 是为 Toy environment 的 `[position, velocity, target]` 设计的，不适合作为 Pendulum 正式 baseline。

---

# 15. BC validation loss

训练完成：

```text
Best validation BC loss:
0.099357

Best validation diffusion loss:
0.476633
```

不能直接将二者比较成“Diffusion loss 大 4.8 倍”。

原因：

MLP：

\[
\|\pi(s)-a\|^2
\]

Diffusion：

\[
\|\epsilon-\epsilon_\theta\|^2
\]

loss 定义不同。

应该主要通过：

```text
environment return
action MSE
```

比较。

---

# 16. Stage3.5 World Model diagnostics

命令：

```powershell
python scripts/evaluate_world_model.py --checkpoint checkpoints/world_model_pendulum.pt --dataset data/pendulum/test.npz --horizons 1,5,10,20,40,80 --output-prefix world_model_pendulum_rollout --env-id Pendulum-v1 --trajectory-steps 80
```

## One-step

```text
next_obs MSE = 0.00006042
reward MSE   = 0.00014670
```

按维度：

```text
obs_0 (cos theta): 0.00001988
obs_1 (sin theta): 0.00003275
obs_2 (theta_dot): 0.00012863
```

---

# 17. World Model open-loop rollout

```text
Horizon     Total MSE

1           0.00006042
5           0.00276908
10          0.01251230
20          0.37353129
40          2.16376675
80          5.79139066
```

最关键现象：

```text
1 → 5 → 10：渐进恶化
10 → 20：突然大幅增长
20 → 40 → 80：严重漂移
```

尤其：

\[
0.01251230\rightarrow0.37353129
\]

说明大约从 10~20 step 开始出现明显的 compounding model error。

---

# 18. World Model 分维度 error

```text
Horizon   cos MSE       sin MSE       theta_dot MSE

1         0.000020      0.000033      0.000129
5         0.000637      0.000999      0.006671
10        0.002642      0.002838      0.032057
20        0.052818      0.044508      1.023268
40        0.386774      0.216432      5.888094
80        1.313888      0.474578      15.585707
```

结论：

\[
\boxed{\theta\_dot\text{ error is the dominant source of long-horizon failure}}
\]

---

# 19. World Model 角度误差

```text
1 step   0.005024 rad
5 step   0.015996 rad
10 step  0.029906 rad
20 step  0.132104 rad
40 step  0.641092 rad
80 step  1.601020 rad
```

80 step：

\[
1.601\text{ rad}\approx91.7^\circ
\]

长期 prediction 的相位已经严重漂移。

---

# 20. World Model 物理约束

Pendulum observation 应满足：

\[
\cos^2\theta+\sin^2\theta=1
\]

监测：

\[
|\hat c^2+\hat s^2-1|
\]

得到：

```text
1 step   0.003886
5 step   0.017036
10 step  0.026533
20 step  0.046556
40 step  0.126856
80 step  0.181853
```

结论：

> 长时间 rollout 后预测状态逐渐偏离真实单位圆状态流形。

但尚未证明这是 theta_dot 漂移的唯一因果原因，只能称诊断现象。

---

# 21. World Model 生成的主要结果文件

```text
runs/world_model_pendulum_rollout.csv
runs/world_model_pendulum_rollout.png
runs/world_model_pendulum_rollout_per_dim.png
runs/world_model_pendulum_rollout_constraint.png
runs/world_model_pendulum_rollout_trajectory.png
runs/world_model_pendulum_rollout_trajectory.csv
```

---

# 22. Stage3.5 Diffusion diagnostics

命令：

```powershell
python scripts/evaluate_diffusion_diagnostics.py --config configs/diffusion_pendulum.yaml --dataset data/pendulum/test.npz --mlp-checkpoint checkpoints/mlp_bc_pendulum.pt --diffusion-checkpoint checkpoints/diffusion_pendulum.pt --sac-checkpoint checkpoints/sac_pendulum.pt --samples-per-state 16 --max-states 2000
```

状态：

```text
states=2000
K=16
device=cpu
```

---

# 23. Dataset stochasticity

相对于 deterministic SAC teacher：

```text
action MSE = 0.068256
action MAE = 0.200459
```

说明 dataset action 与 deterministic SAC action 存在随机性/偏差。

---

# 24. MLP BC diagnostics

```text
MLP vs dataset action MSE = 0.096788
MLP vs SAC teacher MSE    = 0.033329
```

与 return 一致：

```text
MLP = -159
SAC = -152
```

说明 MLP 很好地学习了行为策略。

---

# 25. Diffusion diagnostics

```text
single sample vs dataset MSE = 0.735712
mean-of-16 vs dataset MSE     = 0.325670
best-of-16 vs dataset MSE     = 0.006464

single sample vs SAC MSE      = 0.689920
mean-of-16 vs SAC MSE         = 0.276118

within-state sample std       = 0.588693

single saturation rate        = 3.35%
mean-K saturation rate        = 0.40%
```

最重要：

\[
\boxed{\text{best-of-16 MSE}=0.006464}
\]

解释：

> 对同一个状态生成 16 个 diffusion action 候选时，其中经常存在非常接近数据动作的候选。

但是随机单采样：

```text
MSE = 0.735712
```

很差。

同状态样本标准差：

```text
0.588693
```

也比较大。

所以当前 diffusion 的问题至少包括：

1. 采样分布较宽；
2. 单次部署随机性很大；
3. 分布中心也存在偏差；
4. 候选集合中存在高质量动作，但当前没有可靠机制选择高价值候选。

---

# 26. Diffusion mean-of-K policy

执行：

```powershell
python scripts/evaluate_policy.py --config configs/diffusion_pendulum.yaml --episodes 50 --policies mlp,diffusion,diffusion_mean,sac --diffusion-samples 8 --reference sac
```

结果：

```text
mlp              -159.156 ± 85.598
diffusion        -481.614 ± 269.232
diffusion_mean   -389.111 ± 233.861
sac              -152.480 ± 81.317
```

paired delta relative to SAC：

```text
mlp:
mean_delta = -6.677
95% CI ≈ +/-8.038

diffusion:
mean_delta = -329.134
95% CI ≈ +/-61.808

diffusion_mean:
mean_delta = -236.631
95% CI ≈ +/-47.744
```

因此：

\[
\text{mean-of-K}>\text{single sample}
\]

但：

\[
\text{mean-of-K}\ll\text{MLP/SAC}
\]

说明降低采样方差能改善性能，但不是全部问题。

---

# 27. Stage3.5 当前最合理的解释

## World Model

```text
one-step 很准
↓
open-loop 长期 rollout 迅速漂移
↓
theta_dot error 主导
↓
angle drift
↓
状态逐渐偏离单位圆物理流形
```

研究问题：

> 如何控制 learned dynamics 的 long-horizon compounding error？

---

## Diffusion

```text
Diffusion candidate set 里经常有好动作
↓
但单次 sample 方差很大
↓
mean-of-K 有改善
↓
但 mean 仍明显偏差
↓
需要 value / Q 来识别或引导高价值动作
```

研究问题：

> 如何保留 diffusion 的 action-distribution representation，同时利用 value / Q 选择高价值动作？

注意：目前只是研究假设，尚未验证。

---

# 28. 当前不应该做的事情

不要：

- 继续在 Toy 环境上无止境调模型；
- 为了把 Diffusion BC 的 return 从 -482 调到漂亮数字而无限训练；
- 现在直接上完整 RSSM 后再回来找问题；
- 直接把 World Model + Diffusion 串起来而没有 Offline RL baseline；
- 把 Pendulum 结果写成论文级结论；
- 把 deterministic latent model 称作完整 RSSM；
- 把 Diffusion BC 称作 Diffusion RL；
- 把 Pendulum heuristic 当正式专家策略；
- 只用单个 seed 判断算法有效性。

---

# 29. Stage4 推荐路线

## Stage4A：TD3+BC

目的：

> 正式进入 Offline RL。

为什么先 TD3+BC：

- 和当前 actor/critic 思路接近；
- 能把 BC 与 Q-learning 结合起来；
- 实现成本较低；
- 是从 BC → Offline RL 的合适桥梁。

---

## Stage4B：IQL

重点理解：

\[
Q(s,a)
\]

\[
V(s)
\]

以及 expectile regression。

IQL 的重要性：

- offline 条件下避免直接大量执行 OOD action；
- 适合 mixed-quality dataset。

---

## Stage4C：Diffusion-QL

核心实验：

```text
Diffusion BC
vs
Diffusion-QL
```

这是当前 Stage3.5 diagnostics 最自然的延伸。

如果以后出现：

```text
Diffusion BC      -482
Diffusion-QL      明显接近 SAC
```

就能说明：

> 单纯学习 behavior distribution 不足，而 value guidance 可以把 diffusion policy 推向高价值区域。

但现在不能预设结果。

---

# 30. Stage4 目标实验表

使用完全相同：

```text
data/pendulum/
```

比较：

```text
SAC
MLP BC
Diffusion BC
TD3+BC
IQL
Diffusion-QL
```

核心指标：

```text
mean return
std
median
seed-level paired difference
95% CI
```

未来再加入更多 benchmark。

---

# 31. Stage5 World Model + Offline RL

Stage4 baseline 稳定以后，再把 World Model 加进 Offline RL。

首先不要长 rollout。

建议：

```text
imagined horizon = 1
5
10
20
```

比较：

\[
H\rightarrow\text{policy return}
\]

可能观察：

```text
H=1  提升
H=5  提升
H=10 提升
H=20 下降
```

如果出现“中短 horizon 有益、长 horizon 反而有害”，就能把：

```text
World Model error
```

与：

```text
policy degradation
```

直接关联起来。

---

# 32. Stage6 潜在论文方向

## 方向 A：Uncertainty-aware / Adaptive Rollout

基本结构：

```text
World Model
 ↓
predict next latent/state
 ↓
uncertainty estimate
 ↓
adaptive rollout horizon
 ↓
weighted / truncated imagined data
 ↓
Offline RL / Diffusion RL
```

潜在机制：

\[
w_t=\exp(-\lambda u_t)
\]

或者：

\[
u_t>\tau\Rightarrow\text{truncate rollout}
\]

研究问题：

> 如何避免高不确定性的 imagined trajectories 污染 policy？

---

## 方向 B：Diffusion Candidate + Q-guidance

结构：

```text
state
 ↓
Diffusion policy
 ↓
a1, a2, ..., aK
 ↓
Q(s, ai)
 ↓
choose / weight / guide candidate
 ↓
action
```

Stage3.5 已观察到：

```text
best-of-16 action MSE = 0.006464
```

因此候选空间里存在好动作。

下一步需要证明 Q/value 能否识别这些好动作。

---

# 33. 当前研究路线判断

目前最值得优先尝试的是：

```text
TD3+BC
↓
IQL
↓
Diffusion-QL
```

因为：

1. 用户当前还需要系统理解 Offline RL；
2. Diffusion BC 的 failure mode 已经有明确诊断；
3. Diffusion-QL 是自然的下一步；
4. 之后再考虑 World Model imagined data；
5. 最后根据真实失败模式选择论文创新。

---

# 34. 当前学习资料方向

用户不需要立刻完整学完全部 DL/RL。

推荐：

```text
D2L / PyTorch
    ↓
Sutton & Barto
    ↓
Berkeley CS285
    ↓
SAC
    ↓
Offline RL
    ↓
Diffusion fundamentals
    ↓
Diffusion-QL
    ↓
Dreamer / RSSM
```

Sutton & Barto：

重点：

```text
MDP
Bellman
Monte Carlo
TD
Q-learning
Policy Gradient
```

CS285：

优先：

```text
RL basics
Policy Gradient
Actor-Critic
Q-learning
Model-Based RL
Offline RL
```

---

# 35. 当前代码能力目标

用户应该逐渐能独立解释：

```text
state
action
reward
next_state
terminal
timeout
return

ReplayBuffer
Actor
Critic
Q(s,a)
Bellman target
optimizer
backward
```

SAC 至少要能解释：

\[
y=r+\gamma(1-d)
\left[
\min_iQ_{\bar\phi_i}(s',a')
-\alpha\log\pi(a'|s')
\right]
\]

而不是只知道执行：

```powershell
python scripts/train_sac.py
```

---

# 36. 当前关键实验文件

```text
data/pendulum/
├── train.npz
├── val.npz
└── test.npz

checkpoints/
├── sac_pendulum.pt
├── sac_pendulum_last.pt
├── world_model_pendulum.pt
├── mlp_bc_pendulum.pt
└── diffusion_pendulum.pt

runs/
├── pendulum_dataset_returns.csv
├── world_model_pendulum_rollout.csv
├── world_model_pendulum_rollout.png
├── world_model_pendulum_rollout_per_dim.png
├── world_model_pendulum_rollout_constraint.png
├── world_model_pendulum_rollout_trajectory.png
├── world_model_pendulum_rollout_trajectory.csv
├── diffusion_pendulum_diagnostics.csv
├── diffusion_pendulum_diagnostics_predictions.csv
├── diffusion_pendulum_diagnostics_scatter.png
├── diffusion_pendulum_diagnostics_sample_std.png
└── policy_returns_pendulum_v1.csv
```

---

# 37. 当前常用命令

## 环境

```powershell
conda activate rl_env
cd D:\code\Diffusion-WorldModel-RL
python test_env.py
python scripts/check_env.py --env Pendulum-v1
```

## SAC

```powershell
python scripts/train_sac.py --config configs/sac_pendulum.yaml

python scripts/evaluate_sac.py --config configs/sac_pendulum.yaml --checkpoint checkpoints/sac_pendulum.pt --episodes 20
```

## Dataset

```powershell
python scripts/collect_dataset.py --config configs/dataset_pendulum.yaml

python scripts/analyze_dataset.py --dataset-dir data/pendulum --output runs/pendulum_dataset_returns.csv
```

## World Model

```powershell
python scripts/train_world_model.py --config configs/world_model_pendulum.yaml

python scripts/evaluate_world_model.py --checkpoint checkpoints/world_model_pendulum.pt --dataset data/pendulum/test.npz --horizons 1,5,10,20,40,80 --output-prefix world_model_pendulum_rollout --env-id Pendulum-v1 --trajectory-steps 80
```

## MLP BC

```powershell
python scripts/train_mlp_bc.py --config configs/mlp_bc_pendulum.yaml
```

## Diffusion BC

```powershell
python scripts/train_policy.py --config configs/diffusion_pendulum.yaml
```

## Unified evaluation

```powershell
python scripts/evaluate_policy.py --config configs/diffusion_pendulum.yaml --episodes 50 --policies mlp,diffusion,diffusion_mean,sac --diffusion-samples 8 --reference sac
```

## Diffusion diagnostics

```powershell
python scripts/evaluate_diffusion_diagnostics.py --config configs/diffusion_pendulum.yaml --dataset data/pendulum/test.npz --mlp-checkpoint checkpoints/mlp_bc_pendulum.pt --diffusion-checkpoint checkpoints/diffusion_pendulum.pt --sac-checkpoint checkpoints/sac_pendulum.pt --samples-per-state 16 --max-states 2000
```

---

# 38. Git 工作习惯

以后对已有工程做 patch / 大改动：

```powershell
git status
```

先确认工作区。

如果要建立阶段 checkpoint：

```powershell
git add .
git commit -m "chore: checkpoint before next stage"
```

新 patch：

```powershell
git apply --check patchfile.patch
```

通过后：

```powershell
git apply patchfile.patch
```

不要随便：

```text
git reset --hard
git clean -fd
```

否则可能删除当前未提交的研究代码。

---

# 39. 已经解决过的问题

## matplotlib

曾出现：

```text
ModuleNotFoundError: No module named 'matplotlib'
```

已安装后解决。

建议写入 requirements。

## torch.load FutureWarning

曾出现：

```text
FutureWarning: weights_only=False
```

不是运行错误。

之后可考虑：

```python
torch.load(path, map_location=device, weights_only=True)
```

前提是 checkpoint 内容兼容。

## build_project.py patch conflict

Stage3 patch 最初因为 `build_project.py` 内容基线不匹配而失败：

```text
patch does not apply
```

最后采用不修改 `build_project.py` 的 Stage3 patch。

---

# 40. 当前应该如何向老师汇报

已经整理过：

```text
大创项目阶段进展汇报_2026-09-29.docx
```

汇报内容：

```text
Toy
→ Pendulum
→ SAC
→ 40000-transition offline dataset
→ World Model
→ MLP BC
→ Diffusion BC
→ Diagnostics
```

重点结果：

```text
SAC          -152.48
MLP BC       -159.16
Diffusion    -481.61

World Model:
1-step       0.000060
20-step      0.3735
40-step      2.1638
80-step      5.7914

Diffusion best-of-16 action MSE:
0.006464
```

当前适合请老师指导：

- benchmark 是否尽快扩展；
- TD3+BC / IQL / Diffusion-QL 顺序；
- World Model uncertainty / adaptive rollout 是否值得深入；
- Diffusion candidate + Q-guidance 是否值得深入；
- 论文方向需要补哪些 baseline / task / evaluation。

---

# 41. 当前阶段一句话总结

**项目已经从“AI 辅助搭出的 Toy 原型”进入“拥有真实连续控制 baseline、固定 offline dataset、World Model diagnostics 和 Diffusion diagnostics 的研究原型”。**

目前最明确的两个现象：

\[
\boxed{
\text{World Model：短期预测极准，但长时 rollout 严重漂移}
}
\]

\[
\boxed{
\text{Diffusion：候选集中有好动作，但单次采样分散且缺少 value/Q 选择机制}
}
\]

下一阶段默认：

\[
\boxed{\text{TD3+BC}\rightarrow\text{IQL}\rightarrow\text{Diffusion-QL}}
\]

然后：

\[
\boxed{\text{World Model imagined rollout + Offline RL}}
\]

最后才根据实际结果决定论文创新方向。

---

# 42. 给新 AI 的最终指令

以后如果用户说：

> “下一步怎么做？”

默认按：

```text
1. 检查当前 Stage / git 状态
2. 不重复已经完成的内容
3. Stage4A：TD3+BC
4. 同步解释 Offline RL 理论
5. 跑 Pendulum baseline
6. Stage4B：IQL
7. Stage4C：Diffusion-QL
8. 比较所有 baseline
9. 再加入 World Model imagined rollout
10. 根据真实 failure mode 决定论文创新
```

如果需要写代码：

- 尽量基于当前已有代码修改；
- 不要推倒重写整个仓库；
- 一次只推进一个明确阶段；
- 提供 smoke test；
- 提供正式实验命令；
- 说明每个文件为什么修改；
- 解释关键数学公式与代码的对应关系。

如果用户上传新的代码/日志：

**以最新代码和实际运行结果为最高优先级，覆盖本文件中的旧状态。**
