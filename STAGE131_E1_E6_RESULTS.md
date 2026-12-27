# Stage 13.1 — E1–E6 necessity controls (dev seeds 84–89)

2026-12-27 · pre-registered in [STAGE131_E1_E6_PROTOCOL.md](STAGE131_E1_E6_PROTOCOL.md)
· existing models, no retraining · max 4 tasks per node (`--nodelist` + `%4`)

## Verdict

**The E1–E6 controls materially change the method story.**

1. **HalfCheetah dense1 +125 is not a DDPM/budget effect — it is local trust-region
   search.** TR16 alone gives **+163.6 [136.2, 191.9]** and TR32 **+186.0
   [158.1, 214.2]**; RATSB2 is below both. Unlimited mix is **+267.8 [234.6, 299.3]**.
   Paired model-level contrasts vs RATSB2: TR16 **+38.7 [26.5, 48.9]**, TR32
   **+61.0 [50.0, 70.1]**, Unlimited **+142.9 [123.1, 163.1]**.
2. **RATSB2's DDPM budget hurts HalfCheetah dense1**; it was tuned for Hopper
   safety, not for the no-termination positive-scaling regime.
3. **Walker dense1 agrees**: TR16 gives **+48.3 [0.4, 144.4]**, 6/6; RATSB2 +25.5;
   TR32 +29.9; Unlimited +37.8. Local TR is the best/cleanest safe search; no
   significant evidence that DDPM adds value.
4. **Hopper 12k dense1** with RATSB2 gives **+307.6 [91.2, 570.5]**, 5/6, versus
   +2.1 at 200k; strong training-step × search-density interaction.
5. **E5**: when DDPM budget is exhausted, fallback to anchor (+2.1) is better than
   fallback to the best local-TR action (**−90.6 [−215.3, 39.2]**). The budget's
   benefit in Hopper comes from conservative anchor fallback, not from re-selecting
   local actions.

**Implication:** do not claim "DDPM is necessary" or "RATS-v2 solved the problem"
from HC dense1. The defensible statements are: local TR accounts for the positive
no-termination dense1 scaling; DDPM contributes only in the unrestricted limit and
is harmful when budgeted on HC; Hopper dense1 safety relies on a conservative
anchor fallback after the global authority budget is exhausted.

## E1–E3: HalfCheetah 200k dense1 (B = 5057.9)

| Condition | Return | Δ vs B [95% CI] | wins | paired contrast vs RATSB2 [95% CI] |
|---|---:|---:|---:|---:|
| RATSB2 β=0.6, B_d=2 | 5182.8 | +125.0 [99.4, 150.9] | 6/6 | — |
| **TR-only 16** | 5221.5 | **+163.6 [136.2, 191.9]** | 6/6 | **+38.7 [26.5, 48.9]** |
| **TR-only 32** | 5243.8 | **+186.0 [158.1, 214.2]** | 6/6 | **+61.0 [50.0, 70.1]** |
| **Unlimited** | 5325.7 | **+267.8 [234.6, 299.3]** | 6/6 | **+142.9 [123.1, 163.1]** |

- E1: HC dense1 is already positive with local search only; DDPM is not required.
- E2: at equal non-anchor candidate count (32), local-only beats the DDPM mix.
- E3: unlimited global search is the strongest on HC dense1; the budget is a
  strong-policy/Hopper-oriented constraint that costs HC performance.

## E4: Hopper training-step × search-density

| Condition | Hopper B | Hopper RATSB2 | Δ vs B [95% CI] | wins |
|---|---:|---:|---:|---:|
| 12k standard | 983.6 | 1090.2 | +106.6 [2.8, 212.5] | 5/6 |
| 12k dense1 | 983.6 | 1291.2 | **+307.6 [91.2, 570.5]** | 5/6 |
| 200k standard | 3216.9 | 3291.3 | +74.4 [−73.9, 264.0] | 4/6 |
| 200k dense1 | 3216.9 | 3219.0 | +2.1 [−155.3, 189.8] | 2/6 |

- The same search becomes much more valuable at 12k; at 200k dense1 it is
  neutral/slightly positive. Training degree and frequency interact; search
  density alone is not the story.

## E5: Hopper 200k dense1, DDPM budget-exhaustion fallback

| Fallback after B_d=2 exhausted | Hopper return | Δ vs B [95% CI] | wins |
|---|---:|---:|---:|
| anchor (existing RATSB2) | 3219.0 | +2.1 [−155.3, 189.8] | 2/6 |
| **local-TR re-selection** | 3126.3 | **−90.6 [−215.3, 39.2]** | 1/6 |

Local re-selection is worse than conservative anchor fallback. The value of the
budget in Hopper is tied to **falling back to the conservative anchor**, not to
spending the same budget on another local action.

## E6: Walker 200k dense1 (B = 6044.6)

| Condition | Return | Δ vs B [95% CI] | wins | paired vs RATSB2 |
|---|---:|---:|---:|---:|
| RATSB2 β=0.6, B_d=2 | 6070.1 | +25.5 [−24.3, 98.9] | — | — |
| **TR-only 16** | 6092.9 | **+48.3 [0.4, 144.4]** | 6/6 | +22.8 [−3.4, 57.4] |
| TR-only 32 | 6074.5 | +29.9 [−35.9, 111.3] | 5/6 | +4.3 [−28.2, 35.7] |
| Unlimited | 6082.4 | +37.8 [−6.6, 120.2] | 4/6 | +12.2 [−14.3, 40.2] |

Walker reproduces the HC ordering: TR16 is the best safe point estimate; DDPM and
the budget do not add value at dense1.

## Required narrative corrections

- Delete/avoid "DDPM budget is necessary on dense1" and "RATSB2 beats local search
  on HC dense1"; the opposite is observed.
- HC dense1 positive scaling should be attributed to **local TR (dense1)**; the
  pairing with termination risk remains the leading mechanism.
- The DDPM budget is a **Hopper/termination-risk safety device** that relies on
  anchor fallback and costs performance in no-termination regimes.
- E1–E6 are 6-seed dev; no new holdout claim. Baselines missing for HC/TD3/MR
  (F_H2/H0, L_H2, G0_L+cap2) still need to be added before a final main table.

## Files

```text
STAGE131_E1_E6_RESULTS.md
STAGE131_E1_E6_PROTOCOL.md
docs/results/stage131_e1e6/*.json
runs/stage131_controls/...
```
