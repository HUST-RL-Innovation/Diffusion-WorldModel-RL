# Stage 13.1 — medium-replay dense1 unconstrained baselines (dev 84–89)

2026-12-28 · existing MR IQL actors (200k) + 5-member FQE; 6 seeds/task; 64 starts;
no retraining · per-node ≤4 tasks. **MR actors are the old weak IQL actors**
(B Hopper 790.7 / Walker 1697.6); results are diagnostic only.

## Results (B = 790.7 Hopper / 1697.6 Walker)

| Task | Method | Return | Δ vs B [95% CI] | wins |
|---|---|---:|---:|---:|
| Hopper | F_H0 (32 DDPM, direct mean-FQE) | 827.2 | +36.4 [−173.3, 259.6] | 2/6 |
| Hopper | F_H2 (32 DDPM, 2-step WM) | 819.1 | +28.4 [−97.7, 145.3] | 4/6 |
| Walker | **F_H0** | 2743.7 | **+1046.1 [−66.2, 2120.8]** | 4/6 |
| Walker | **F_H2** | 927.9 | **−769.7 [−1510.9, −96.1]** | 2/6 |

## Reading

- MR Hopper (weak actor) shows only small, non-significant F_H0/F_H2 changes; no
  collapse in dense1 despite B=790.7.
- MR Walker F_H0 is strongly positive in point estimate (+1046.1) with a very wide
  CI crossing zero; F_H2 is significantly negative (−769.7). So H2 WM again
  harmful here, while direct-Q search is strongly positive on the weak Walker
  actor.
- Because the MR actor/IQL baseline is known to be weak and provisional (see
  reference-IQL diagnostic), these baseline numbers are **not final MR evidence**;
  a rerun with reference-IQL actors/FQE is required.
- L_H2 was not run on MR; G0_L+cap2 requires Twin-Q FQE checkpoints (missing).
- 6 seeds, dev only; no holdout.

## Files

```text
STAGE131_MR_BASELINES_RESULTS.md
docs/results/stage131_baselines/mr_{hopper,walker}_dense1_{F_H0,F_H2}.json
runs/stage131_baselines/mr_*/...
```
