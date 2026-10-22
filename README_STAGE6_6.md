# Stage6.6 — 风险感知安全回退与结项集成

本分支是项目结项版本的安全回退实验与最终材料：

- `scripts/stage66_safe_planner.py`：在 trust-region planner 的候选不确定性超过阈值时，
  回退到冻结 SAC actor；阈值在 dev seeds 121000–121049 上选择；
- `scripts/stage66_aggregate.py`：dev 阈值 sweep、final 配对比较；
- `scripts/stage66_latency.py`：batch=1 的 CPU 推理时延；
- `scripts/stage66_plots.py`：报告图；
- `FINAL_REPORT.md`：结项技术报告；
- `docs/results/stage66/`：dev/final CSV、时延、图。

## 结果摘要

- dev 选择：`safe_0.002`，OOD mean -177.1（SAC -177.3，planner -310.9），fallback 20.1%；
- final（100 episodes × 3 seeds）：safe 在六个任务上与 SAC 基本重合；
  相对 planner 提升 +73.9 / +164.8 / +72.9 / +188.2 / +72.2 / +107.1；
- 结论：安全回退消除了 planner 的退化，把策略恢复到 SAC 水平；不是超过 SAC 的性能改进。

## 复现

```bash
python scripts/stage66_safe_planner.py \
  --tasks pendulum,pendulum_mass15,pendulum_length08,pendulum_gravity12,pendulum_noise005,pendulum_delay1 \
  --seeds 43,44,45 --episodes 100 --seed-start 120000 --thresholds 0.002 --device cpu
python scripts/stage66_aggregate.py --out runs/stage66/analysis_final
python scripts/stage66_latency.py --device cpu --repeats 100
python scripts/stage66_plots.py
```

Slurm：`slurm/stage66_dev_cpu.sbatch`、`slurm/stage66_final_cpu.sbatch`。
