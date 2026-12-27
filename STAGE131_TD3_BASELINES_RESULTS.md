# Stage 13.1 — TD3+BC dense1 unconstrained baselines (dev 84–89)

2026-12-27 · TD3+BC actors 200k, 5-member FQE; 6 seeds/task; 64 starts; no retrain;
per-node ≤4 tasks.

## Results

Hopper B = 3191.2; Walker B = 6047.0.

| Task | Method | Return | Δ vs B [95% CI] | wins |
|---|---|---:|---:|---:|
| Hopper | **F_H0** (32 DDPM, direct mean-FQE) | 253.3 | **−2937.9 [−3294.4, −2477.1]** | 0/6 |
| Hopper | **F_H2** (32 DDPM, 2-step WM) | 240.9 | **−2950.3 [−3345.8, −2466.2]** | 0/6 |
| Hopper | RATSB2 β=0.6, B_d=2 (earlier) | 3293.3 | +102.1 [−137.0, 447.8] | 3/6 |
| Walker | **F_H0** (32 DDPM, direct mean-FQE) | 272.1 | **−5774.9 [−5879.9, −5673.0]** | 0/6 |
| Walker | RATSB2 β=0.6, B_d=2 (earlier) | 6046.5 | −0.5 [−63.3, 66.8] | 4/6 |

## Reading

- On termination-risk tasks (Hopper/Walker), **unconstrained F_H0/F_H2 collapse
  catastrophically** with TD3+BC as well (Hopper −2938/−2950; Walker F_H0 −5775).
- RATSB2 keeps TD3+BC safe (+102 Hopper, −0.5 Walker); this is the regime where
  the gate/budget is actually doing work.
- Compare HalfCheetah dense1 (no termination): F_H0 **+937.5**, L_H2 **+803.4**,
  while F_H2 **−990.2**. Thus the baseline ordering reverses with termination:
  unconstrained direct-Q search helps when there is no fall risk, but is
  catastrophic when a misstep can terminate the episode.
- This supports the "termination-risk amplification" mechanism and the claim that
  RATSB2 is a **safety** method, not a universally best search method.
- Caveats: 6 seeds; TD3 dense5/standard unconstrained baselines not run; L_H2 on
  TD3 not run; G0_L+cap2 still needs Twin-Q FQE checkpoints (missing for TD3).

## Files

```text
STAGE131_TD3_BASELINES_RESULTS.md
docs/results/stage131_baselines/td3_hopper_dense1_{F_H0,F_H2}.json
docs/results/stage131_baselines/td3_walker_dense1_F_H0.json
runs/stage131_baselines/...
```
