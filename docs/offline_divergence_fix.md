# Stage4 Offline 训练退化修复（基于 Stage4 hybrid 工程）

## 观测

本次日志：BC warmup normalized BC loss 降到 ~0.03；随后 12k 次 offline SAC 更新中 BC loss 从 ~0.03 升至 ~0.46，最终 held-out action MSE = 1.713541、离线策略 10 episode 平均 return = -1306.84。

这属于训练过程中明显的行为漂移，不能视为成功的 offline RL baseline。

## 可能机理（基于源码分析，并非唯一已证实原因）

Stage4 旧版本 actor loss: `alpha * logprob - Q(s, pi(s)) + bc_weight * BC`。其中 Q 项使用未归一化值，BC 固定为 5.0；离线训练中 Q 尺度变化或对数据集之外动作错误高估可能导致 BC 约束不足。旧程序只保存离线训练最后一步，丢失早期较好策略。

## 修正

1. 可选 Q 归一化（默认在 offline 阶段启用）：只对 actor loss 的 `-Q` 部分乘 `actor_q_weight / max(1, mean(abs(Q(s,a_dataset))))`；不改变 critic Bellman target，不改变 entropy 项系数。
2. 每 500 offline updates 在 val.npz 上测动作 MSE，不用 test split，不用环境 return 来筛选离线 checkpoint。
3. 保留 warmup / last / selected 三类 checkpoint，最后恢复根据 validation MSE 选出的 *完整* 模型和 optimizer state，再继续 online fine-tuning。
4. 当验证集行为 MSE 连续 3 次超过 warmup 值的 2 倍时终止离线预训练，以减少无意义的发散更新。
5. 增加 `q_data_mean`、`q_policy_mean`、`actor_q_weight_effective`、`val_action_mse` 诊断日志。

**注意：** 使用行为 MSE 作为离线选择标准是安全兜底，不是证明 offline RL 超越 BC；可能选回纯 BC warmup 策略。要报告独立的 offline critic 学习效果和策略改进，还需更多诊断和种子/环境评估。

## 安装

在 Stage4 hybrid 分支且工作区干净的情况下：

```powershell
git status
git switch -c stage4-offline-stability-fix
git apply --check stage4_hybrid_offline_stability_fix.patch
git apply stage4_hybrid_offline_stability_fix.patch
python -m pytest -q tests/test_hybrid.py
```

如果当前分支已修改相关四个文件，应先提交或手动合并再打 patch。

## 重跑（使用新 run_name 避免覆盖历史）

```powershell
python scripts/train_hybrid.py --mode offline --config configs/hybrid_pendulum.yaml --run-name offline_stable
```

应重点检查：

- `[bc_warmup] held-out action MSE`；
- `[offline_val] step=... action_mse=...`；
- 是否发生 early stop；
- `[offline] restored selected checkpoint at update=...`；
- `offline_end` 的 mean return。

输出模型：

```text
checkpoints/hybrid/offline_stable_warmup.pt
checkpoints/hybrid/offline_stable_offline_last.pt
checkpoints/hybrid/offline_stable_offline.pt    # selected
```

输出数据：

```text
runs/hybrid/offline_stable_summary.json
runs/hybrid/offline_stable_training.csv
runs/hybrid/offline_stable_evaluations.csv
```

若通过再执行（不会修改旧版结果）：

```powershell
python scripts/train_hybrid.py --mode hybrid --config configs/hybrid_pendulum.yaml --run-name hybrid_stable
python scripts/train_hybrid.py --mode online_only --config configs/hybrid_pendulum.yaml --run-name online_stable
```

说明：当前开发容器缺少 Gymnasium 和用户的 Pendulum 数据；可执行 Toy 端到端回归测试，但不能声称实际 Pendulum 新版训练表现已验证。需由用户本机运行确认。
