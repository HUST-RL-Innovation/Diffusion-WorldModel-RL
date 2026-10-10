# Stage5 候选动作级诊断 (2026-10-09)

只添加文件，不覆盖已有 Stage5 模型、配置和训练结果。

- `scripts/stage5_probe_ranker.py`：同一组 K=4 DDPM 候选上计算 Q-only、reward-only、world-full、精确 Pendulum H=2 + 同一 SAC Critic 终端 bootstrap 的分数，跟踪 first/world-full 两种策略实际轨迹。
- `slurm/stage5_action_probe_l40.sbatch`：使用远程 L40 执行诊断。
- `tests/test_stage5_action_probe.py`：解析 Pendulum 动力学转换测试。

## 使用方法

```bash
python -m zipfile -e Stage5_Action_Level_Probe.zip .
conda activate rl_stage42
python -m pytest -q tests/test_stage5_action_probe.py
sbatch slurm/stage5_action_probe_l40.sbatch
```

输出：`runs/stage5/action_probe/{candidate_trace.csv,episode_returns.csv,summary.json}`。

脚本固定选择已发现的严重失败种子和若干对照种子，属于**机制诊断而非统计显著性评估**。所有世界模型、策略、SAC 模型权重均保持冻结，真实 Pendulum 环境只在执行被选动作时前进一步；其余候选的即时转移由已知 Pendulum-v1 真实物理方程计算，不增加真实环境步数。

`exact_h_bootstrapped` 为短期真实动力学 + **同一冻结 SAC Critic** 的混合代理分数；它**不是真实的长期 Q 值**。不能把该评分高低解读为真实 200 步回报优势。

特别注意：脚本沿用 Stage5 评估的 episode RNG 公式。因此在对应模型、K=4、H=2、uncertainty_weight=1、评估配置一致时，`first`/`world_full` 回合 Return 应复现原有 `rank_first`/`planner_k4` 的对应种子结果（允许有限浮点误差）。

诊断会重点比较：`selected_full_delta`、`selected_true_bootstrapped_delta`、`selected_next_obs_rmse`、`selected_model_score_error`、`oracle_surrogate_regret`、`dist_to_sac`、`sat_selected`。
