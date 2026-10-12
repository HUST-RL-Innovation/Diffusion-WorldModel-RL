# Stage5.1 延续实验：梯度与机制诊断（不重训）

## 研究问题

现有 Full / No-Q / No-Imagine / Neither × training seeds 43,44,45 已完成。此补充实验不修改原有训练，不用 Stage5.1 已经用于正式评估的环境种子 60000—60099。使用原始 **val.npz** 采样固定 minibatches 对训练好的策略进行梯度解析。

当前原始目标（与 `models/stage5/policy.py` 一致）：

`L = 1.0 L_BC + 0.25 L_Q + 0.10 L_Imagine + 0.5 L_Anchor`（Full）。

1. `grad_norm_*`：各 **未经权重缩放** 损失对 Diffusion Policy 参数的梯度范数。
2. `grad_norm_weighted_*`：真正施加到该变体优化目标的梯度范数。对移除的损失项严格为零。
3. `grad_cos_q_imagine`：直接 Q 与完整 Imagine 的梯度余弦相似度（**同一采样动作/mini-batch**）。
4. `grad_cos_q_model_only`：直接 Q 与移除终端 Critic bootstrap 后的 Imagine 梯度余弦相似度，判断短期动力学奖励是否贡献了不同方向的学习信号。
5. `terminal_q_abs_share_proxy`：根据各样本终端价值与短期模型回报的**绝对值比例**计算的描述性代理指标；不是模型误差占比，也不是统计意义上的因果贡献率。
6. `clip_fraction`：归一化 DDPM **最终裁剪前** 超出 `[-1,1]` 的动作元素比例；用于识别是否存在梯度截断风险。不测量所有神经网络梯度受影响比例。
7. `q_imagine_value_corr`：同一 minibatch 中当前动作 Q 与 Imagine 总回报的相关系数，不同于历史“跨 123 个日志点”的时间序列相关系数。

**重要边界**：
- 对于 No-Q/No-Imagine/Neither，仍然计算被关闭损失项的 **counterfactual 未加权梯度**，便于比较模型训练后的几何结构；这些梯度并没有在原训练中使用。
- 每个变体均读取其已有 *最终* checkpoint。结果属于训练结束后局部梯度诊断，并非完整训练轨迹上的梯度历史。
- `model_only` 仅将 Imagine 的 `bootstrap_weight` 从 1 改为 0；仍有模型预测奖励及不确定性惩罚，不等同真实环境回报。
- 不更新参数、不修改 checkpoint、不采集新环境数据、不写入已有 Stage5/5.1 日志。

## 安装

在已有 Stage5.1 仓库根目录：

```bash
cd ~/workspace/Diffusion-WorldModel-RL
git status --short
# 确认上一次 Stage5.1 所有训练任务都已结束
unzip -n Stage5_1_Gradient_Continuation.zip -d .
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python -m pytest -q tests/test_stage51_gradient_probe.py
```

只添加新脚本、测试、说明和 Slurm；没有任何对 `models/stage5/` 的覆盖补丁。

## 先跑单个 smoke（推荐）

必须在 **GPU 计算节点** 中，或改 `--device cpu` 做有限 CPU smoke：

```bash
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python -u \
  scripts/stage51_gradient_probe.py \
  --config configs/stage51_full_s43.yaml \
  --device cuda --batches 2 --batch-size 64
```

> 如果执行过 `full/s43` 的 smoke，完整矩阵重跑时会因已有输出而安全停止。先检查文件并**将 smoke 输出目录移走备份**，或初次 smoke 使用独立 `--output-dir runs/stage51/diagnostics/smoke_full43`。

推荐的独立 smoke 命令：

```bash
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python -u \
  scripts/stage51_gradient_probe.py \
  --config configs/stage51_full_s43.yaml \
  --device cuda --batches 2 --batch-size 64 \
  --output-dir runs/stage51/diagnostics/smoke_full43
```

## Slurm 并行诊断

```bash
cd ~/workspace/Diffusion-WorldModel-RL
sbatch slurm/stage51_gradient_l40.sbatch
squeue -u "$USER"
```

默认 12 个任务 (`--array=0-11%1`)，每个使用 1 张 L40，每个 8 个 batch，所有随机采样均以 `probe-seed + training_seed` 固定。Slurm **没有 `#SBATCH --mem` 行**。

全做完后：

```bash
/home/hlx/.local/miniconda/envs/rl_stage42/bin/python scripts/stage51_gradient_aggregate.py
```

结果：
- `runs/stage51/diagnostics/gradient/<variant>/s<seed>/gradient_batches.csv`
- `runs/stage51/diagnostics/gradient/<variant>/s<seed>/gradient_summary.json`
- `runs/stage51/diagnostics/gradient/analysis/gradient_per_seed.csv`
- `runs/stage51/diagnostics/gradient/analysis/gradient_by_variant.csv`

每次正式任务都不允许覆盖同名输出。检查后若确需补跑，必须将旧结果另行归档，并明确采用新的目录。

## 如何解读

1. 若 `grad_cos_q_imagine` 接近 +1、而 `grad_cos_q_model_only` 显著降低，说明在当前终点模型上 Q 终端 bootstrap 可能使两项信号高度重叠。**注意不能由此直接断言训练中的冗余性**。
2. 若 Imagine 的加权梯度范数明显小于 BC 和 Anchor，说明其直接参数更新贡献可能较弱；需要考虑梯度方向、优化历史和梯度裁剪共同作用。
3. 若 `clip_fraction` 较高，DDPM 边界裁剪可能损失价值梯度，需要进一步记录训练时随步数的裁剪率；低裁剪率也不能证明其它问题不存在。
4. 不要使用预注册评估集 60000—60099 再调权重。进一步提出算法变更时，使用新验证任务和新最终留出种子，避免基于已查看的评估结果重复选择。

## 后续待实验

- 动作候选排序的世界模型误差 / Critic 误差反事实归因（需要控制环境状态的额外工具，**本补丁不声称完成**）。
- 独立 Anchor 消融（必须独立重训并保存新模型，**本补丁不声称完成**）。
