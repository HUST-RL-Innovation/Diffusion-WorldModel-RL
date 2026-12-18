# Stage 13.0 Phase 0 — 现有 shard 行为诊断与等暴露量时间拆解

2026-12-17 · P0-1 零算力诊断；P0-2 新收集 3,072 回合

**结论：**

1. **Hopper 的 F−L 差异主要是“存活长度”造成的**：F 对 F−L 为正的模型显著延长存活，对 F−L 为负的模型缩短存活；平均 length component +358.0，rate component −39.3。
2. **Walker2d 的 F 劣势同时来自更短存活和更低单步回报**：length component −138.7，rate component −203.8；终止率本身几乎没有变化（F 96.6% vs L 96.1%），但 F 的单步回报明显更低（4.16 vs 4.84）。
3. **等暴露量的 front-8 vs back-8 拆解支持“后段为主”**：前 8 次机会的加权 F−L 为 +15.2 [−10.6, 42.4]，后 8 次为 **+198.0 [110.7, 266.6]**；交互项 −11.1 [−64.3, 38.7]。所有臂的实际搜索调用数均接近 16 次（前 8 / 后 8 各 8 次），消除了 1 次 vs 15 次的暴露量混淆。

这两项结果分别对应 roadmap 的 P0-1 与 P0-2；P0-3（GPU 迁移）见下一节状态。

## 1　P0-1：F−L 分化是存活还是单步回报？

数据：R07 部署 shard，Hopper/Walker 各 24 模型 × 128 起点；比较 F 与 L 的 `return`、`length`、`terminated`、`truncated`、`return/length`。每个模型先对 128 个起点求均值，再在 24 个模型上汇总；bootstrap 重采样模型（20,000 次，种子 119120）。

这里的 F−L 是**描述性的模型平均 F−L 对比**，不是 Stage 12.0 的 LF32−Shuffle 匹配对比；二者回答不同问题。

精确分解：

```text
return_F − return_L
  = (len_F − len_L) × (rate_F + rate_L)/2        # length component
  + (len_F + len_L)/2 × (rate_F − rate_L)        # rate component
```

### 汇总

| 指标 | Hopper | Walker2d |
|---|---:|---:|
| F−L 平均回报差 [95% CI] | **+318.69 [99.43, 543.77]** | **−342.52 [−486.54, −211.76]** |
| length component | **+357.99 [141.66, 581.53]** | **−138.75 [−240.23, −49.30]** |
| rate component | −39.30 [−56.85, −20.50] | **−203.78 [−250.38, −157.66]** |
| Δlength（F−L） | +100.18 [39.20, 163.22] | −45.51 [−68.37, −25.29] |
| Δtermination rate | −0.114 [−0.181, −0.051] | +0.004 [−0.007, 0.015] |
| F / L 平均长度 | 412.5 / 312.3 | 363.7 / 409.2 |
| F / L 终止率 | 84.4% / 95.7% | 96.5% / 96.1% |
| F / L 截断率 | 15.6% / 4.3% | 3.4% / 3.9% |
| F / L 单步回报 | 3.418 / 3.559 | 4.156 / 4.837 |
| F−L 为正的模型 | 15 / 24 | 3 / 24 |
| corr(F−L, Δlength) | 0.998 | 0.995 |
| corr(F−L, Δrate) | 0.423 | 0.803 |

- **Hopper**：F 对整体是正效应，但几乎完全由长度解释；F 降低了终止率（84.4% vs 95.7%），提高了截断率（15.6% vs 4.3%），但单步回报略低。F−L 与 Δlength 的相关为 0.998。
- **Walker2d**：F 整体更差，长度与单步回报都为负；终止率没有明显变化，说明 Walker 的 F 问题不是“更容易摔”，而是“更早/更差地执行”。F−L 与 Δrate 的相关为 0.803。

![P0 survival/rate decomposition and equal-exposure front/back](docs/results/stage130_p0_shards/p0_survival_frontback.png)

**图 1. 左/中：模型级 F−L 的 Δlength–Δrate 分布（颜色为 F−L 回报）；右：等暴露量 front-8/back-8 的加权 F−L。**

### 模型异质性

按模型平均 F−L 排序，取两端各 6 个模型：

| 组 | Hopper F−L | Hopper Δlength | Hopper 终止率 F/L | Walker F−L | Walker Δlength | Walker 终止率 F/L |
|---|---:|---:|---:|---:|---:|---:|
| F 最有利 6 个 | +1091.7 | +316.7 | 57.0% / 92.6% | +37.1 | +11.3 | 98.7% / 98.3% |
| F 最不利 6 个 | −299.1 | −68.2 | 99.6% / 97.0% | −798.4 | −116.6 | 92.4% / 89.8% |

- Hopper 的 F 收益模型几乎都是“F 让 Hopper 活得更久”；F 损害模型则是“F 让 Hopper 更早倒”。
- Walker 最不利模型即使终止率略低，F 的 length 和 rate 仍同时下降（length component −458.1、rate component −340.3），不是单纯摔倒率问题。
- 因此，**termination 预测头对 Hopper 特别关键，但不能单独解释 Walker**；Walker 还需要动作/评分质量与更密集的搜索协议。

## 2　P0-2：等暴露量 front-8 / back-8 交叉

设计：Hopper 新模型 60–83，640000–640063 共 64 个起点。

- `FL`：机会 0–7 用 F，8–15 用 L；
- `LF`：机会 0–7 用 L，8–15 用 F；
- `FF`/`LL`：全部 16 次分别用 F/L，复用 R07 部署记录；
- 新增 24×64×2 = **3,072 回合**；QA 8 回合 FF/LL 与 R07 完全一致。
- 所有混合臂均执行全部 16 次机会；实际调用数均值 FL 16.000、LF 15.999（前/后各 8），平均长度 FL 374.0、LF 410.2。

定义（前/后各 8 次，完全对称）：

```text
front = [(FF−LF)+(FL−LL)]/2
back  = [(FF−FL)+(LF−LL)]/2
interaction = FF−FL−LF+LL
total = FF−LL = front + back
```

20,000 次 bootstrap，按 24 模型、4 批（或 8 批敏感性）、64 起点重采样；权重为 R06 LF32 选择。

| 分量 | 4 批权重估计 [95% CI] | 8 批权重敏感性 [95% CI] |
|---|---:|---:|
| front（前 8 次） | +15.24 [−10.63, 42.44] | +18.01 [−8.12, 45.03] |
| back（后 8 次） | **+197.99 [110.74, 266.62]** | **+199.19 [116.79, 265.58]** |
| interaction | −11.07 [−64.27, 38.70] | −11.04 [−63.10, 38.81] |
| total | +213.23 [120.29, 287.77] | +217.20 [130.88, 288.15] |

不加权：front +128.9、back +212.8、interaction −206.3、total +341.7。

- **前段效应小且跨零；后段效应大且稳定为正**。
- 因为前后各 8 次、实际调用数几乎完全相同，这直接回应了 X01/X02-A 的“1 次 vs 15 次”暴露量批评。
- interaction 仍跨零，不能写“后段一定比前段重要”；只能说在这套 16 次机会、每 5 步一次、每段 8 次的协议下，后段整组决策对应大部分匹配收益。
- **直接配对检验（2B-2c）**：`back − front = LF − FL` 的加权估计为 **+182.75 [95.34, 256.73]**（4 批；8 批敏感性 +181.19 [96.16, 254.50]；不加权 +83.89）。因此“后段 > 前段”本身显著，不只依赖 interaction 跨零。
- 这是同一批新模型上的补充机制实验，不改变 C1/C2 的主判据；也不作为新方法验证。

## 3　P0-3 状态

- GPU 资源：hep0 的 `hepnode1–3` 各有 2×L40；`hep0` 登录节点无 GPU，需通过 Slurm `--gres=gpu:L40:1`。
- L40 smoke：IQL、Twin-Q FQE、WM with done head、WM without done head、DDPM 各 100 步在单 L40 上全部通过；训练脚本与配置见 `scripts/stage130/`。
- `prepare_minari_dataset.py` 已参数化，支持任意 Minari MuJoCo 数据集导出并写入 `manifest.json`。
- Phase 1 全量队列已提交（12 seeds ×2 tasks，种子 84–95）：
  - IQL 200k：`15299`（24 jobs，6 GPU 并发，运行中）
  - FQE Twin-Q 100k：`15306`（依赖 IQL）
  - WM 30k：`15307`（done）与 `15308`（no-done）
  - DDPM 50k：`15309`
- 当前状态与 Gate 1 记录见 `STAGE130_ROADMAP_STATUS.md`；结果写入 Stage 13，不回写 Stage 12.0 冻结数值。

## 4　文件

```text
STAGE130_P0_RESULTS.md
docs/results/stage130_p0_shards/{p0_summary.json,p0_model_summary.csv,p0_pairs.csv}
docs/results/stage130_p0b_frontback/{p0b_all.csv,p0b_effects.json,p0b_qa.json}
scripts/stage130/{p0_shard_diagnostics.py,p0b_front_back.py,p0b.sbatch}
```

P0-2 归档 SHA：

`e98ad8f67c7f7c02234bfb1b2a4c9c8e90708be690f88d30ad4e9a80a50268c4`
