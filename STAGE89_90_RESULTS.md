# Stage8.9 / 9.0：Q-gap 自适应 K 与组合触发

## 1. Q-gap 自适应（Stage8.9）

信号：

```text
abs(Q1 - Q2) at current state > threshold → K=4
否则 → K=32
α=0.5
```

dev seeds 151000–151019，20 episodes × 3 seeds，nominal：

| Q-gap threshold | mean | mean K |
|---:|---:|---:|
| 0.05 | -344.9 | 10.1 |
| 0.1 | -274.3 | 15.8 |
| **0.2** | **-235.1** | 20.0 |
| 0.5 | -290.6 | 24.9 |

final seeds 150000–150049，50 episodes × 3 seeds，threshold=0.2：

| gravity | mean | median | tail<-500 | mean K |
|---|---:|---:|---:|---:|
| 10 | -393.4 | -233.2 | 14.3 | 17.2 |
| 12 | -429.4 | -358.3 | 14.3 | 16.4 |

与 ensemble disagreement 自适应（-393.4/-419.9，mean K≈20）几乎持平；调用更少，但仍是 K=4 在 nominal 更好（-325.0）。

## 2. 组合触发（Stage9.0）

OR 触发：

```text
Q-gap > 0.2 或 disagreement > 0.003 → K=4
```

dev nominal，3 seeds × 20 episodes：

| method | mean | mean K |
|---|---:|---:|
| Q-gap only | -235.1 | 20.0 |
| disagreement only | -233.5 | 25.1 |
| OR combo | -286.3 | 17.9 |

组合触发比单独信号都差，未进入 final。

## 3. 结论

- Q-gap 是有效的风险信号，但单独用仍不能稳定超过固定 K=4；
- 组合信号没有带来增益；
- 当前自适应方法的价值主要是“在等预算下明显优于固定 K=20”，不是“全面超过 K=4”；
- 下一步需要更贴近“长期损害”的信号，例如候选分数分散度、短期-长期排序相关性代理，或 Q ensemble 下界，而不是继续调阈值。
