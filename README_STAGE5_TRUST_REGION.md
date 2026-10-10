# Stage5 保守候选动作筛选消融（无需重新训练）

## 为什么做

17 个有意选取的失败/对照种子发现，规划器失稳与远离 SAC 动作、更大模型评分误差相关；这是观察性关联，不是因果证明。
本补丁实现 **以 Diffusion 原始首个候选动作为锚点** 的 hard trust region：只允许 `max(abs(candidate - first)) <= trust_radius` 的候选参与原始 `world_full` 排序。候选 0 总是保留。

## 包含文件

- `models/stage5/planner.py`：增加可选 `trust_radius` 参数；默认为 `None`，保持之前功能不变。
- `scripts/stage5_evaluate.py`：从 `planner.trust_radius` 读取参数。
- `scripts/stage5_make_trust_configs.py`：创建半径 0.25、0.5、1.0 的独立配置。
- `slurm/stage5_trust_region_l40.sbatch`：每组 50 episodes L40 对照评估。
- `tests/test_stage5_trust_region.py`：回归测试。

## 远程执行

```bash
cd ~/workspace/Diffusion-WorldModel-RL
# 应为 stage5-worldmodel-diffusion 分支
 git branch --show-current
cp models/stage5/planner.py models/stage5/planner.py.before_trust_region.bak
cp scripts/stage5_evaluate.py scripts/stage5_evaluate.py.before_trust_region.bak
python -m zipfile -e Stage5_Trust_Region_Ablation.zip .
conda activate rl_stage42
python -m pytest -q tests/test_stage5_trust_region.py tests/test_stage5_planner_ranking.py
python scripts/stage5_make_trust_configs.py
sbatch slurm/stage5_trust_region_l40.sbatch
```

保留已训练权重不变，输出在 `runs/stage5/trust_k4_r025/`, `r050/`, `r100/`，每组包括 evaluation_episodes.csv/evaluation_summary.json/paired_deltas.csv。请按固定的原始 Diffusion RL Return=-246.673 和原世界规划 K4 Return=-372.455 进行同种子对照。

**警告**：`trust_radius` 仅限制偏离第一个候选动作，不保证环境安全或真实回报改善。动作离 SAC 越远的关联也可能是策略已失稳后的结果。并且 world_full 差的回合可能来自模型分布外泛化和/或 Critic 偏差，需要真实动力学长期回报对照实验进行机制区分。
