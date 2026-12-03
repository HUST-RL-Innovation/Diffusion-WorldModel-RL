# 中期检查后的推进记录（hep0）

对应《项目中期检查表》第五部分“下阶段研究计划及主要措施”。

## 1. 2026 年 11 月：修正潜空间训练梯度与验证集使用

已完成：

- Dreamer `reinforce` 的 critic 梯度修复：value 不再放在 `no_grad` 内；
- latent BC 增加 `--val-latents`：val 选 checkpoint，test 独立；
- 增加 Dreamer with-BC / without-BC 对照；
- 结果（3 seeds × 100 episodes）：
  - latent BC（val 选择）nominal **-143.5**；
  - Dreamer + BC prior nominal **-156.0 ± 21.1**；
  - Dreamer 无 BC prior nominal **-1297.5 ± 74.2**；
  - 结论：Dreamer 结果主要来自行为先验，不是有效想象学习。

对应代码：`models/stage68/dreamer.py`、`scripts/stage67_latent_bc.py`、`tests/test_stage68.py`。  
对应结果：`docs/results/stage71/`。

## 2. 2026 年 12 月：潜空间与扩散融合、保守规划复验、代表性任务与标准基线

已完成：

- **latent-conditioned diffusion**：条件从 obs 换成 RSSM `h+z`；
  - nominal **-596.0**，比 latent BC -143.5、obs Diffusion BC -393.2 都差；
  - 明确负结果：单纯换条件不构成有效融合，仍需 value/planning 或联合训练。
- **TD3+BC 标准离线基线**：
  - nominal **-146.4**，mass **-199.3**，length **-123.5**，gravity **-226.0**，noise **-147.2**，delay **-149.8**；
  - 接近 SAC -143.3，明显强于 MLP BC。
- **多维动作任务：LunarLanderContinuous-v3（2D 动作）**：
  - SAC teacher 150k steps，best eval 253.96；数据 100 episodes，平均 233.08；
  - 50 episodes × 3 seeds：
    - SAC 216.4 / 88%；
    - MLP BC 237.0 / 91%；
    - TD3+BC 248.7 / 95%；
    - Diffusion BC -43.1 / 0%。
  - 结论：多维任务上 BC/TD3+BC 可以超过 SAC 的确定性评估（数据为随机 SAC，数据均值 233），Diffusion 仍失败。
- 保守规划与回退机制已在 Stage6.6 复验：safe 六任务 ≈ SAC，相对 planner +72~+188；本轮未重复。
- latent diffusion 标准化后 nominal 从 -596.0 改善到 -221.6；进一步加 Q/Imagine/Anchor 到 -189.7，但仍不如 latent BC -143.5。
- **LunarLander 闭环**：ensemble + planner_sac 226.4/90%，略高于 SAC 216.4/88%，但低于 MLP BC 237.0、TD3+BC 248.7；Diffusion planner -168.3。
- **Lunar safe 重标定**：dev 145000–145049；阈值 0.03 → 223.5/89%，0.05 → 219.6/89%，都低于无回退 planner 226.4/90%；Lunar 上不应使用当前回退机制。
- **IQL**：nominal -144.5，mass -189.8，length -122.0，gravity -167.0；与 SAC 持平/部分更好，是当前最强标准离线基线。
- **更强 latent 融合**：qstrong/qonly/imagine 的 s43 探针到 -180~-185；但 imagine 3 seeds mean -193.7，未复现，权重扫描不是瓶颈。
- **latent-space planning**：RSSM prior + latent diffusion 候选 + latent BC 锚，nominal -150.3，明显优于 latent diffusion RL -189.7，接近 latent BC -143.5；mass -246.2 与 latent BC 持平，gravity -376.1 仍差。
- **端到端联合训练**：RSSM + latent diffusion 联合优化 1000 steps，nominal -241.3，显著差于 latent BC/planning；朴素端到端 destabilizes，需要 freeze/alternating 或梯度尺度控制。
- **候选规模机制审计**：同一 32 候选池；nominal planner 访问状态 K=4/32 的 80 步优势 -0.310/-1.439；真实两步 + 终端 Q 仍 -1.437；去掉终端 Q 更差（-2.358）；闭环 K=4→32 平均回报 -407.8→-723.6（nominal）、-438.3→-868.9（gravity）。
- **终端 Q 校准**：α=0.5 在 dev 选中；final K=32 从 -723.6/-868.9 改善到 -654.8/-828.0，但没有追平 K=4（-325.0/-464.7）。
- **状态自适应 K**：disagreement>0.003 用 K=4，否则 K=32；final -393.4/-419.9，平均 K≈20，优于固定 K=20（-602.3/-762.5）。
- **Q-gap 自适应**：|Q1-Q2|>0.2 用 K=4，否则 K=32；final -393.4/-429.4，平均 K≈17；组合触发 dev 更差，未采用。仍不如固定 K=4（nominal -325.0）。
- **Q-LCB 终端价值**：tail_q=min(Q1,Q2)-β|Q1-Q2|，β=1.0；K=32 final -563.7/-788.5，优于 α=0.5 的 -654.8/-828.0，但仍不如 K=4；Q-gap+K=4+Q-LCB 组合 -420.5/-425.3，没有新增益。
- **候选 margin 自适应 K**：K=4 候选 top1-top2 margin<0.01 时扩到 K=32；final -394.9/-478.2，mean K≈13；nominal 与 Q-gap 自适应相近，gravity 更差，仍不如固定 K=4。
- **K=4 局部扰动**：在 K=4 最优候选附近采样 M 个高斯扰动再评分；dev best -299.9，低于 K=4 baseline -253.5；局部细化失败，说明瓶颈在评分排序而非候选精度。
- **Lunar proposal 修复**：用 SAC 动作+噪声替代 diffusion 候选，闭环从 0% 提升到 65–69%；但 K=4→32 的 mean 基本持平（188.7→180.1），没有复现 Pendulum 的候选规模退化。
- **Lunar trust-region 强 planner**：SAC 候选 + trust 0.25，K=4/8/16/32 mean 228.1/232.6/234.2/234.3，success 91/92/93/89%；强 planner 下候选数不退化，说明 Pendulum 的候选规模效应是条件性的，不是普适规律。
- **Pendulum proposal×trust 2×2**：diffusion 无 trust K32 -654.8/-828.0；加 trust 1.0 后 -274.8/-339.7；SAC 候选无 trust K32 -184.5/-241.7；SAC+trust K32 -170.6/-228.0。候选规模退化主要是“弱 proposal + 无 trust”的交互，不是普遍规律。
- **Lunar proposal×trust 2×2**：diffusion 无 trust K4/K32 -164.8/-225.2；diffusion+trust .25 -162.2/-164.9；SAC 无 trust 188.7/180.1；SAC+trust 228.1/234.3。跨任务复现“弱 proposal + 无 trust 才退化”。
- **配对 bootstrap**：Pendulum diffusion 无 trust K32-K4 =-329.7/-363.3（CI 均负）；diffusion+trust g12 +80.0（CI 正）；SAC+trust -3.2/-35.4；Lunar diffusion 无 trust -60.5（CI 负）。退化统计显著且条件性成立。
- **SAC+diffusion 混合候选**：强 SAC planner 228.1/91%；混入 4/8 个 diffusion 候选后 223.9/226.1，success 83%；trust_diff=1.0 降到 195.4。混合候选无收益。
- **训练阶段 diffusion prior**：TD3+BC actor 加 diffusion BC 先验，prior weights 0/0.05/0.1/0.25；s43 nominal -146.0/-151.1/-152.0/-157.0，单调变差；训练阶段辅助先验不成立。
- **Protocol v2（嵌套候选池）**：diffusion 无 trust K4/K32 -375.3/-654.8（g10）、-408.4/-828.0（g12）；trust 1.0 -254.4/-274.8、-427.5/-339.7；SAC 几乎平；random/subset 对照支持“评分选择是瓶颈”。
- **Lunar 反事实修正**：reset-seed + 动作前缀重放，max_verify=0；SAC visited oracle +2.158，true2+Q +0.296，pred -0.419；planner visited oracle +1.812，true2+Q +0.356，pred -0.093；Stage8.4 旧数字作废。
- **Minari Walker2d 复验**：mujoco/walker2d/medium-v0（1044 episodes，obs17/action6），TD3BC teacher + diffusion BC + 5-member world model；3 seeds × 18 states/group。K4/K32 均差于 TD3BC baseline（-2.6~-7.2），oracle 比 TD3BC 高 +22.5~+29.0；pred-oracle 重合 1.9~5.6%。公开高维任务支持“候选池有空间、评分选不出”。
- **Walker2d 预测器**：score std/margin/unc/Q gap/action std 训练线性 harm 预测器，held-out seed AUC 0.45~0.51；预测规则失败，需报告负结果。
- **Walker2d IQL 强基线**：IQL 闭环 1554.2 vs TD3BC 1324.2（高方差）；状态级 oracle 相对 IQL +16.3/+12.8，pred 相对 IQL -18.5/-13.3；bootstrap CI 支持 oracle/scoring gap，但 K32-K4 的 CI 跨 0，Walker 不支持显著 K 退化。
- **Pendulum goal-conditioned pilot**：未来状态目标 + upright 测试目标；goal MLP/扩散闭环 -900/-543（K32），远差于 existing diffusion -153 和 teacher -149；候选池 oracle 也低于 baseline。该 goal-construction 失败，不扩展 Lunar/Walker。
- **Lunar 跨任务审计**：oracle 80 步 +4.5~+7.2，pred/true2+Q 接近 0，pred-oracle 重合≈随机；Lunar diffusion 闭环全 0%，需要更强 proposal。

未完成：

- 真正稳定的端到端 RSSM+diffusion 训练仍未成立；当前最佳 latent 路线是 latent BC 或 latent planning；
- 真实机器人/MuJoCo 未接入。

## 3. 2027 年 1 月：冻结、统一指标、归档、复现检查

待做：

- 统一 `docs/results/` 与 `runs/` 的指标口径；
- 归档数据、checkpoint、日志、代码版本（manifest + SHA256）；
- 在一台干净机器上跑 `README_FINAL` 的复现检查；
- 冻结最终方案，不再新增主实验。

## 4. 2027 年 2–3 月：结题材料、答辩、论文问题

待做：

- 结题报告/答辩 PPT 定稿；
- Q&A、Demo 录屏；
- 凝练论文问题（不把大创结项与论文投稿混在一起）。

## 当前 hep0 位置

```text
代码/数据/checkpoint：
~/workspace/Diffusion-WorldModel-RL

运行结果：
~/workspace/Diffusion-WorldModel-RL/runs/stage72/
~/workspace/Diffusion-WorldModel-RL/runs/stage73/

结果快照：
docs/results/stage72/
docs/results/stage73/
```

远程结果仍在 `/workspace`/RAID 上，重要结果需另存备份。
