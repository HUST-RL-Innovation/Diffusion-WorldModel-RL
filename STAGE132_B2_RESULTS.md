# Stage 13.2 Phase B2 — Kostrikov-IQL single-seed gate (Hopper/Walker MR s84)

2026-12-28 · fixed MR splits (`data/stage131/{hopper,walker}_mr_fixed`) · seed 84 ·
200k IQL · 64 standard starts · B = direct actor.

## Implementation

Added `--kostrikov-iql` and `--normalize-rewards`:

- live `v(nobs)` for Q-target; EMA `q1_target/q2_target` for V-loss and advantage;
- D4RL reward normalization by episode-return range;
- raw advantage, `exp(beta*adv).clamp(max=100)`, no extra unweighted BC;
- cosine actor LR schedule.

Observed q_loss fell from the old 28–64 to **5.0 (Hopper) / 5.6 (Walker)**;
reward scales 0.313 / 0.239.

## Result (seed 84)

| Task | B return | mean length | Gate threshold | Gate |
|---|---:|---:|---:|---|
| Hopper MR | **1476.4** | 450.4 | ≥2500 | **FAIL / KILL** |
| Walker MR | **2382.6** | 603.3 | ≥3000 | **FAIL / KILL** |

Compare same-seed diagnostics:
- Hopper: weak IQL fixed β3 = 1050.6; reference extraction fixed β3 = 1589.9;
  Kostrikov-IQL = 1476.4. The full Kostrikov change did **not** beat the simpler
  reference extraction on Hopper.
- Walker: old weak fixed actor was 1697.6; Kostrikov-IQL = 2382.6 (better, but below
  3000 and not a direct reference-extraction control).
- q_loss is now normal (<6), so the remaining gap is not reward-scale loss.

## Gate decision

**KILL the medium-replay main-table branch** per the pre-registered B2 threshold
(Hopper <2500, Walker <3000). Do not include MR as a main confirmatory cell unless a
later dedicated baseline audit reaches literature level. Keep the MR split/IQL
diagnostics as an honest side note. No further MR seeds/FQE/WM retraining now.

## Files

```text
STAGE132_B2_RESULTS.md
docs/results/stage132_b2_iql/eval_{hopper,walker}.json
checkpoints/stage132_b2_iql/iql_{hopper,walker}_s84_kostrikov.pt
```
