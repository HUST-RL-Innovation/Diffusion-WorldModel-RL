# Stage9.3：候选分数 margin 自适应 K

## 方法

先用 K=4 候选池打分，计算 top1-top2 margin：

```text
margin < threshold → 扩展到 K=32
否则 → 用 K=4 的 top1
```

这不是“状态不确定性”，而是候选池内部的排序置信度。

## dev（20 episodes × 3 seeds，nominal）

| margin threshold | mean | mean K |
|---:|---:|---:|
| 0.005 | -288.0 | 10.8 |
| **0.01** | **-277.1** | 14.5 |
| 0.02 | -290.6 | 18.9 |
| 0.05 | -339.0 | 23.5 |

## final（50 episodes × 3 seeds，threshold=0.01）

| gravity | mean | median | mean K | tail<-500 |
|---|---:|---:|---:|---:|
| 10 | -394.9 | -233.0 | 13.4 | 14.0 |
| 12 | -478.2 | -401.2 | 12.2 | 19.3 |

## 结论

- margin 触发很省调用（mean K≈13）；
- nominal 和 Q-gap/disagreement 自适应差不多（约 -395）；
- gravity 明显更差（-478 vs -420/-429）；
- 仍不如固定 K=4（-325/-465）；
- 候选池内部排序 margin 不是一个可靠的“该扩大搜索”信号。

## 当前所有自适应触发总结

| 触发信号 | nominal | gravity 12 | mean K |
|---|---:|---:|---:|
| ensemble disagreement | -393.4 | -419.9 | ~20 |
| Q-gap | -393.4 | -429.4 | ~17 |
| Q-gap + Q-LCB | -420.5 | -425.3 | ~18 |
| candidate margin | -394.9 | -478.2 | ~13 |
| **固定 K=4** | **-325.0** | -464.7 | 4 |

**固定 K=4 仍是 nominal 最强；自适应只在 gravity 上有一点优势，且不稳定。**

## 下一步

- 不再调触发阈值；
- 转向 **候选生成/评分目标**：例如对 K=4 的候选做局部扰动、或在扩散 proposal 里直接生成多样性更高的候选；
- Lunar 先解决 proposal 0% success 的问题。
