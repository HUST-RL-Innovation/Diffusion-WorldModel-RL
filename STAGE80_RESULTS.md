# Stage8.0：RSSM + diffusion 端到端联合训练

## 方法

从 Stage6.5 RSSM 与 normalized latent diffusion BC 初始化，联合优化：

```text
L = L_world (recon + reward + β KL)
  + 0.5 * L_diffusion(BC)
condition = posterior [h, z]
```

扩散 BC 的梯度会回传到 RSSM（`encode_sequence_state_grad`）。  
1000 steps，batch=8，seq=16，world_lr=5e-5，policy_lr=1e-4。

## 结果（3 seeds × 100 episodes）

| task | joint RSSM+diffusion | latent BC | latent diffusion RL | latent plan |
|---|---:|---:|---:|---:|
| nominal | -241.3 | **-143.5** | -189.7 | **-150.3** |
| mass 1.5 | -404.5 | -246.8 | -299.9 | **-246.2** |
| length 0.8 | -306.2 | **-133.8** | -163.2 | -135.3 |
| gravity 12 | -656.8 | **-312.8** | -434.4 | -376.1 |
| noise 0.05 | -245.6 | **-144.0** | -190.8 | -149.4 |
| delay 1 | -250.1 | **-145.6** | -196.4 | -155.0 |

分 seed（nominal）：s43 -221.8、s44 -272.0、s45 -230.3。

## 结论

- 朴素端到端联合训练**没有改善**，反而明显变差；
- 扩散 BC 梯度回传会扰动 RSSM 表征，世界模型 loss 虽然仍低，但控制性能下降；
- 说明“端到端”不能只是把两个 loss 相加；需要 freeze/alternating、梯度尺度控制、或只在 latent 上做策略学习；
- 当前最好的 latent 路线仍是：**latent BC（-143.5）** 或 **latent planning（-150.3）**，而不是 joint fine-tune。
