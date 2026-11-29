# Stage7.2 / 7.3 结果：潜空间扩散融合与 TD3+BC

## Stage7.2：latent-conditioned diffusion（RSSM h+z → diffusion）

在 hep0 上用 Stage6.5 的 RSSM latent 训练条件扩散策略：

```text
condition = [h_t, z_t] (192 维)
policy = 16-step DDPM
train = 28k transitions × 3 seeds
eval = 100 episodes × 3 seeds
```

| task | latent diffusion | latent BC | obs Diffusion BC | SAC |
|---|---:|---:|---:|---:|
| nominal | **-596.0** | -143.5 | -393.2 | -143.3 |
| mass 1.5 | -814.2 | -246.8 | — | -191.2 |
| length 0.8 | -747.1 | -133.8 | — | -126.7 |
| gravity 12 | -958.9 | -312.8 | — | -181.6 |
| noise 0.05 | -612.3 | -144.0 | — | -145.1 |
| delay 1 | -634.6 | -145.6 | — | -149.9 |

结论：**把 diffusion 的条件从 obs 换成 RSSM latent，并没有形成有效融合**；latent diffusion 比 latent BC 和 obs Diffusion BC 都差。  
原因与 MountainCar 类似：扩散采样只给出候选，没有 value/planning 选择；latent 条件维度高、采样方差大，单独 BC 不能稳定控制。

### 补充：latent 标准化（Stage7.2b）

对 latent 做训练集 per-dim 标准化后再训练条件扩散（3 seeds × 100 episodes）：

| task | latent diffusion（未标准化） | latent diffusion（标准化） | latent BC |
|---|---:|---:|---:|
| nominal | -596.0 | **-221.6** | **-143.5** |
| mass 1.5 | -814.2 | -387.8 | -246.8 |
| length 0.8 | -747.1 | -245.1 | -133.8 |
| gravity 12 | -958.9 | -581.0 | -312.8 |
| noise 0.05 | -612.3 | -221.8 | -144.0 |
| delay 1 | -634.6 | -231.1 | -145.6 |

标准化把 nominal 从 -596.0 拉到 -221.6，说明 **latent 的尺度/条件归一化是必要的**；但仍明显不如 latent BC，单纯“latent + diffusion”仍不是有效融合。

补充：在 s44 上做 Q-filter（K=8，用 SAC Q 选候选）反而更差（nominal -1165.8），说明当前 Q 对 latent-diffusion 候选的动作分布外推不可靠；该诊断只有单 seed，未作为正式 3-seed 结果。

## Stage7.3：TD3+BC 标准离线基线

3 seeds × 100 episodes：

| task | TD3+BC | SAC | MLP BC |
|---|---:|---:|---:|
| nominal | **-146.4** | -143.3 | -148.4 |
| mass 1.5 | **-199.3** | -191.2 | -217.3 |
| length 0.8 | **-123.5** | -126.7 | -128.7 |
| gravity 12 | **-226.0** | -181.6 | -790.9 |
| noise 0.05 | **-147.2** | -145.1 | -149.1 |
| delay 1 | **-149.8** | -149.9 | -152.9 |

结论：TD3+BC 是一个强而稳定的标准离线 RL 基线；nominal 仅比 SAC 差约 3 分，重力 OOD 也远好于 MLP BC。  
这补上了“标准基线”的一项，但不改变“没有超过 SAC”的主结论。

## 对中期检查“下阶段计划”的对应

- 11 月“修正潜空间训练梯度与验证集使用”已在 EPIC A100 完成（Stage7.1）；本阶段继续做潜空间+扩散融合。
- 12 月“完善潜空间与扩散策略融合”：已实现 latent-conditioned diffusion 并得到明确负结果；说明单纯换条件不够，需要 value/planning 或联合训练。
- “补充标准基线”：TD3+BC 已完成，结果接近 SAC。
- “补充代表性任务”：多维动作任务仍未完成，仍是下一阶段工作。
