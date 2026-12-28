# Stage 13.1 — RPF + independent-target FQE diagnostic (Hopper seeds 84–89)

2026-12-28 · pre-registered in [STAGE131_RPF_PROTOCOL.md](STAGE131_RPF_PROTOCOL.md)
· 5 members · 100k steps · 12k/200k actors · Hopper only · no retuning.

## What changed

- Each member regresses to **its own target net** (no mean target).
- Each member has a **fixed random MLP prior** (scale 1.0) added to its Q; prior
  parameters are fixed, main-net gradients active.
- Shared batch remains; 100k steps; same data and hyperparameters.

## Training diagnostics

- `ens_std` rose from old Hopper ~0.42–0.45 to **2.31–3.0**.
- Train/val TD errors stayed finite (e.g. seed84 12k final: val_td_rmse 0.647,
  val_q_mean 361.6, ens_std 2.31).

## RATSB2 results (β=0.6, DDPM budget 2)

| Actor | Protocol | B | RATSB2 | Δ vs B [95% CI] | override |
|---|---|---:|---:|---:|---:|
| 12k | standard | 983.6 | 981.3 | −2.3 [−50.2, 24.9] | 1.6% |
| 200k | standard | 3216.9 | 3217.6 | +0.7 [−3.0, 5.3] | 2.7% |
| 200k | dense1 | 3216.9 | 2825.4 | **−391.5 [−659.2, −153.7]** | 0.8% |

- **Z separation did not improve** — it worsened:
  - 12k standard: z mean 0.094, z>1.5 **0.0%**;
  - 200k standard: z mean 0.130, z>1.5 **0.05%**;
  - old shared-target: 0.27 / 0.44% (200k standard), 0.44 / 0.17% (12k).
- RATSB2 nearly stops overriding on standard (1.6–2.7%) and returns ≈B.
- On 200k dense1, even 0.8% overrides cause **−391.5**, 0/6 seeds — worse than old
  RATSB2 (+2.1). The repaired ensemble is not a safe uncertainty signal.

## Reading

- **Independent target + random prior alone does not fix the Z-score
  resolution/separation problem; it over-inflates uncertainty and/or biases Q.**
  The old shared-target ensemble was not the only problem; prior scale / target
  variance / bootstrap may dominate.
- Do not claim "fixed FQE" or "RPF solves uncertainty"; this is a negative
  small-scale diagnostic. Need separate ablations (independent target only,
  bootstrap, prior scale sweep) before attributing.
- The original RATSB2 empirical safety on Hopper remains from the old ensemble; the
  repaired variant currently loses that safety and should not replace it.
- 6 seeds, Hopper only, dev; no new holdout.

## Files

```text
STAGE131_RPF_RESULTS.md
docs/results/stage131_rpf/{12k_standard,200k_standard,200k_dense1}.json
docs/results/stage131_rpf/rpf_train_s84_12k.log
checkpoints/stage130_ens_rpf_{12k,200k}/...
```
