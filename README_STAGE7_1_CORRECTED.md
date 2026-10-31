# Stage7.1 修正实验（EPIC A100）

本目录记录针对评审意见中 **第 3 条（Dreamer critic 梯度路径）** 与 **第 4 条（latent BC 用测试集选模型）** 的修正实验。  
第 1、2、5 条属于负结果/覆盖范围，不是本次代码修正实验。

**结果摘要**：latent BC（val 选择、test 独立）nominal -143.5；Dreamer 修正 critic 后 +BC prior nominal -156.0，无 BC prior -1297.5。  
完整结果见 [`STAGE71_RESULTS.md`](STAGE71_RESULTS.md)，数据表见 `docs/results/stage71/`。

## 修正内容

### 1. Dreamer critic 梯度

原实现 `models/stage68/dreamer.py` 的 `reinforce` 模式在 `torch.no_grad()` 中计算 value：

```python
with torch.no_grad():
    value = actor.value(feat)
...
critic_loss = ((returns.detach() - values) ** 2).mean()
```

因此 `critic_loss.requires_grad == False`，critic 完全没有训练。  
修正后：value 在 no_grad 外计算，world step 仍在 no_grad 内；critic 保留梯度，actor 的 advantage 使用 detached baseline。

新增测试：`tests/test_stage68.py::test_reinforce_critic_has_gradient`。

### 2. latent BC 验证集选择

原 `scripts/stage67_latent_bc.py` 使用 `--test-latents` 做 checkpoint 选择。  
修正后新增 `--val-latents`：用 val 选 best，test 只做最终报告。

### 3. Dreamer 归因控制

新增两组：

- `dreamer_bc`：latent BC 初始化 + BC 正则（行为先验）；
- `dreamer_nobc`：无初始化、无 BC 正则，只靠 latent imagination actor-critic。

用于区分“行为先验”与“想象学习”的贡献。

## EPIC 存储位置

按 EPIC 文档的推荐结构：

```text
/workspace/envs/individual/zhoujiaqi/                 # 环境说明；实际使用共享 env
/workspace/data/individual/zhoujiaqi/Diffusion-WorldModel-RL/
    code, configs, data/stage64, checkpoints/stage65_v2, checkpoints/stage67
    runs -> /workspace/runs/EPIC-RL/zhoujiaqi
/workspace/runs/EPIC-RL/zhoujiaqi/stage71/
    latents/, dreamer_bc/, dreamer_nobc/, latent_bc/, eval_*, logs/
/workspace/temp/individual/zhoujiaqi/                 # 可删除缓存
```

说明：`/workspace/runs/individual` 当前不可写，使用可写的 `EPIC-RL` 组目录；`/workspace` 是 RAID0、无备份，重要结果需另行备份。

## 共享 Python 环境

```text
/workspace/envs/EPIC-RL/epic_rl/bin/python
torch 2.9.1+cu128, gymnasium 1.2.3
```

## 作业

```bash
cd /workspace/data/individual/zhoujiaqi/Diffusion-WorldModel-RL
sbatch slurm/epic/stage71_export.sbatch        # 导出 train/val/test latents
sbatch --dependency=afterok:<export_job> slurm/epic/stage71_latent_bc.sbatch
sbatch slurm/epic/stage71_latent_eval.sbatch
sbatch slurm/epic/stage71_dreamer.sbatch       # bc + nobc, 6 个子任务
sbatch slurm/epic/stage71_dreamer_eval.sbatch
```

每个作业的日志：

```text
/workspace/runs/EPIC-RL/zhoujiaqi/stage71/logs/
```

## 结果

- `latent_bc_val_s{43,44,45}.pt`：val 选择、test 独立；
- `dreamer_bc_s{43,44,45}.pt`：修正 critic + BC 先验；
- `dreamer_nobc_s{43,44,45}.pt`：修正 critic、无 BC 先验；
- 评估输出：`runs/stage71/latent_eval/`、`runs/stage71/eval_bc/`、`runs/stage71/eval_nobc/`；
- 汇总：`runs/stage71/analysis/`。
