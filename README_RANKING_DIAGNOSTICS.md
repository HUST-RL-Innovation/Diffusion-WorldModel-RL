# Stage5 规划器候选排序机制消融补丁

补丁以 `Stage5_L40_Remote_Ready.zip` 解压后的 Stage5 为基础，只覆盖：

- `models/stage5/planner.py`
- `scripts/stage5_evaluate.py`
- 新增 `tests/test_stage5_planner_ranking.py`

保留之前 Stage5 DDPM 对齐、闭包修复；默认 `score_mode: world_full` 的运行路径不变。

`planner.score_mode` 支持四个值：

- `world_full`：原来世界模型回报、不确定性惩罚、SAC Critic 终端价值的组合；
- `first`：生成同样 K 个动作，直接执行第一个，不做排序；
- `q_only`：只用当前状态 SAC Critic `min(Q1,Q2)` 选择；
- `reward_only`：只用世界模型预测的 H 步累计奖励（如 uncertainty_weight 非零，仍包含惩罚），无 Critic 终端 bootstrap。

请将 `uncertainty_weight` 设为 `0` 以隔离奖励本身；同时固定 `candidates=4,horizon=2`，防止引入其他变量。

从代码层面，`reward_only` 的第二步动作仍按冻结的 SAC actor 产生；不是“纯 diffusion 的完整两步路径”。

## 解压与测试

```bash
cd ~/workspace/Diffusion-WorldModel-RL
cp models/stage5/planner.py models/stage5/planner.py.before_rank_ablation
cp scripts/stage5_evaluate.py scripts/stage5_evaluate.py.before_rank_ablation
python -m zipfile -e Stage5_Ranking_Diagnostics.zip .
conda activate rl_stage42
python -m pytest -q tests/test_stage5.py tests/test_stage5_ddpm_alignment.py tests/test_stage5_evaluation_bindings.py tests/test_stage5_planner_ranking.py
```

## 三组实验配置

```bash
python - <<'PY'
import copy
from pathlib import Path
import yaml
base=yaml.safe_load(Path('configs/stage5_pendulum.yaml').read_text())
for mode in ['first','q_only','reward_only']:
    c=copy.deepcopy(base)
    c['planner'].update(candidates=4,horizon=2,uncertainty_weight=0.0,score_mode=mode)
    c['output_dir']=f'runs/stage5/rank_{mode}'
    Path(f'configs/stage5_rank_{mode}.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
PY
```

运行单项（在 Slurm L40 分配内运行）：

```bash
python -u scripts/stage5_evaluate.py --config configs/stage5_rank_q_only.yaml --device cuda --episodes 50 --policies diffusion_rl_ddpm,wm_diffusion_rl
```

附录：`first` 的随机数轨迹不保证与 K=1 **逐动作完全相同**，因 K=4 候选为向量化采样；这是候选生成方式负对照，而不是逐 bit 恒等性测试。
