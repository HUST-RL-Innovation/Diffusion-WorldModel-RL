# Stage10.2：Protocol v2（嵌套候选池）

## 修复

之前的 Stage9.7/9.8 里，K=4 和 K=32 是分别采样，K=4 不保证是同一 32 池的前四项。
Protocol v2 固定：

```text
先生成 32 个候选
K=4 = 前 4 个
K=32 = 全部 32 个
同一 anchor、同一评分器、同一 reset seed
```

## 2×2 主结果

| source | trust | gravity | K4 | K32 |
|---|---|---:|---:|---:|
| diffusion | none | 10 | -375.3 | **-654.8** |
| diffusion | 1.0 | 10 | -254.4 | -274.8 |
| SAC | none | 10 | -174.4 | -184.5 |
| SAC | 1.0 | 10 | -167.6 | -170.6 |
| diffusion | none | 12 | -408.4 | **-828.0** |
| diffusion | 1.0 | 12 | -427.5 | **-339.7** |
| SAC | none | 12 | -216.9 | -241.7 |
| SAC | 1.0 | 12 | -192.6 | -228.0 |

结论与旧版一致，但现在是干净的嵌套候选对照：

- diffusion 无 trust：K32 严重退化；
- trust 显著削弱退化，gravity 12 甚至反转；
- SAC proposal 下 K 几乎平；
- 候选规模效应是条件性的。

## Paired bootstrap

K32-K4，episode-level，10k resamples：

| source | trust | g | diff | 95% CI |
|---|---|---:|---:|---:|
| diffusion | none | 10 | -279.5 | [-350.4, -209.7] |
| diffusion | none | 12 | -419.6 | [-499.2, -335.0] |
| diffusion | 1.0 | 10 | -20.5 | [-49.9, 7.9] |
| diffusion | 1.0 | 12 | +87.9 | [50.0, 126.0] |
| SAC | none | 10 | -10.2 | [-20.2, -0.1] |
| SAC | none | 12 | -24.8 | [-40.9, -11.2] |
| SAC | 1.0 | 10 | -3.1 | [-6.4, -0.8] |
| SAC | 1.0 | 12 | -35.4 | [-46.5, -24.7] |

## 选择规则对照

同一 diffusion 候选池：

| trust | g | K | model | random | subset_model |
|---|---:|---:|---:|---:|---:|
| none | 10 | 4 | -375.3 | -304.3 | -371.3 |
| none | 10 | 32 | **-654.8** | -288.6 | **-639.1** |
| 1.0 | 10 | 4 | -254.4 | -309.1 | -238.1 |
| 1.0 | 10 | 32 | -274.8 | -301.5 | -259.0 |
| none | 12 | 4 | -408.4 | -556.2 | -404.4 |
| none | 12 | 32 | **-828.0** | -597.1 | **-824.6** |
| 1.0 | 12 | 4 | -427.5 | -603.6 | -435.6 |
| 1.0 | 12 | 32 | **-339.7** | -577.5 | -341.1 |

关键：

- K32 的灾难不是“候选顺序/前四项特殊”：`subset_model`（随机取 4 个 + 模型选择）同样退化；
- random selection 不会灾难性退化，但整体明显弱于模型选择；
- 说明问题主要在**评分选择**，不是候选数量本身或前四项顺序。

## 文件

```text
docs/results/stage102/README.md
docs/results/stage102/protocol_v2_primary.csv
docs/results/stage102/protocol_v2_controls.csv
scripts/stage102_protocol_v2.py
slurm/stage102_v2_primary_cpu.sbatch
```
