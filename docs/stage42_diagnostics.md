# Stage4.2：Offline-to-Online SAC 早期策略退化诊断与对照干预

## 目标与已知现象

Stage4.1 的 Offline 初始策略在 `Pendulum-v1` 上的 50-episode 均值为 `-139.01`；Baseline 仅在线更新 2000 步后均值约为 `-1074`，随后恢复。Stage4.1 三组单因素消融（在线 BC、离线重放比例、在线学习率）没有证实最终 Return 优势。**Stage4.2 优先定位原因，随后检验可控干预**；任何干预在实际评估前均属研究假设。

## 设计与数据泄漏防护

所有方案共享同一个 `offline_stable_offline.pt`，只更换在线训练 seed，使用固定评估 reset seeds。`val.npz` 仅作**诊断探针**，决不用于在线梯度更新或在线模型选择。评估 episode 单独记账。诊断探针的确定性 Bellman TD 误差不含 SAC 熵项，因此是 **TD proxy**，不是训练时使用的真正 SAC stochastic TD target。

### 5 个实验设置

| 变体 | 修改 | 检验的假设 |
|---|---|---|
| `baseline` | 仅启用诊断，不改变 Stage4.1 在线损失 | 复现崩溃轨迹 |
| `q_norm` | `online.normalized_actor_q=true` | 未归一化 Q 的权重尺度是否驱动 Actor 漂移 |
| `critic_delay` | 前 500 步 Critic-only，冻结 Actor 和 Alpha | 给 Q 价值估计留出缓冲更新期是否有用 |
| `actor_anchor` | 增加原始 Offline Actor 的动作 MSE 约束，从权重 5 在 2000 步线性退到 0 | 约束策略偏离是否缓解早期退化 |
| `combined` | 前三项合并 | 检验组合而非纯单因素效果，不用它归因单个机制 |

`stage42.torch_threads: 1` 用于控制小网络在 CPU 上的线程开销，可按本机实测修改。

### 指标

- `actor_ref_mse`：当前 Actor 和离线锚点 Actor 对相同 `val` 状态的动作均方误差。
- `q_data_disagreement`：两个 Q 在相同离线 `(s,a)` 上的预测差绝对值均值。
- `q_data_policy_gap`：确定性 `Q(s, pi(s)) - Q(s, a_dataset)` 估计差，仅用于趋势监控。
- `td_proxy_mse_q1 / q2`：不消耗随机数的确定性 Bellman 代理 TD 误差，用于排查 Critic 漂移。
- `actor_log_std_mean / alpha`：Actor 输出分布尺度和 SAC 温度。
- `offline_fraction_actual`：真实每个 batch 的离线采样比例，而非仅配置值。
- `online_episodes.csv`：真实训练环境下完成的 episode 回报。**这是实际在线交互回报，不是 deterministic evaluation Return。**

### 安装与数据

环境：`python -m pip install -r requirements-dev.txt`

前置：`data/pendulum/train.npz`、`val.npz`，以及 **已选择的** `checkpoints/hybrid/offline_stable_offline.pt`。确认阶段分支：`git branch --show-current`，建议 `stage4.2-diagnostics`。

### 测试

```powershell
python -m pytest -q tests/test_hybrid.py tests/test_stage41.py tests/test_stage42.py
```

### Smoke test（建议先进行）

```powershell
python scripts/run_stage42.py --variants baseline,q_norm --seeds 42 --online-steps 500 --eval-episodes 2 --eval-every 250 --output-root runs/stage42_smoke --checkpoint-root checkpoints/stage42_smoke
python scripts/evaluate_stage41.py --manifest runs/stage42_smoke/manifest.json --episodes 5 --steps 0,250,500 --output-root runs/stage42_smoke/evaluation
```

### 正式运行：先诊断，再展开全部变体

```powershell
python scripts/run_stage42.py --variants baseline,q_norm,critic_delay,actor_anchor,combined --seeds 42,43,44 --online-steps 10000 --eval-every 2000 --eval-episodes 10 --output-root runs/stage42_full --checkpoint-root checkpoints/stage42_full

python scripts/evaluate_stage41.py --manifest runs/stage42_full/manifest.json --episodes 50 --steps 0,250,500,1000,2000,4000,6000,8000,10000 --output-root runs/stage42_full/evaluation

python scripts/plot_stage41.py --csv runs/stage42_full/evaluation/aggregate_curves.csv --output runs/stage42_full/evaluation/return_curves.png

python scripts/plot_stage42_diagnostics.py --csv runs/stage42_full/baseline_s42/model_stage42_diagnostics.csv --output runs/stage42_full/baseline_s42/plots
```

**资源提示：** 五组×三种子，额外初期检查点都需要评估 episode；可先运行单种子的 `baseline,q_norm`。`--eval-every` 为普通周期，早期检查点由 `stage42.evaluation_steps` 决定；本阶段没有用评估结果回滚或选择优化器更新，因此不属于在线 oracle 控制。

### 输出结构

```text
runs/stage42_full/
  manifest.json
  configs/<variant>_s<seed>.yaml
  <variant>_s<seed>/
    model_summary.json
    model_training.csv
    model_evaluations.csv
    model_stage42_diagnostics.csv
    model_stage42_online_episodes.csv
  evaluation/
    episode_returns.csv
    per_seed_curves.csv
    aggregate_curves.csv
    paired_vs_baseline.csv
    evaluation_summary.json
checkpoints/stage42_full/<variant>_s<seed>/model_step_XXXXXXXX.pt
```

## 判定标准与局限

重点报告前 250/500/1000/2000 步的 Return、动作偏移、Critic TD proxy、真实在线累计回报；与 Baseline 对比后再判断如何修改训练机制。当前三训练种子置信区间衡量的是**共享离线 checkpoint 条件下**的在线 RNG 不确定性；不能推广到独立预训练运行，最终最好再做 5–10 个种子的严格复核。

Stage4.2 仍然是 **SAC 基线的稳定性诊断**，不是世界模型或 Diffusion RL 算法本身。更复杂世界模型和 Diffusion 研究属于 Stage5。
