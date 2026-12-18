# Stage 13.0 Phase 2B-2a — scorer / proposal / horizon mechanism diagnostics

2026-12-18 · 6 seeds 84–89 · 12 models · 64 starts · 200k IQL models · no retraining

## Purpose

Gate 1 failed at 200k IQL; Phase 2B identified training steps as the primary cause. This
zero-retraining experiment asks **why full search is so harmful at 200k**:

1. Are F/L candidate pools missing the base action `a_B`? How often is it overridden?
2. Does replacing Twin-Q FQE with IQL's own conservative Q relieve the harm?
3. Is the harm from the 2-step world model or from the critic alone (`H=0` vs `H=2`)?
4. Do selected actions differ from anchors in distance, Q disagreement, WM
   disagreement, and done probability?

## Design

Variants (all standard stride 5, 16 opportunities, done-head WM, 200k actors):

- `B`: direct IQL execution (no search).
- `FQE_H2_L/F`: terminal Twin-Q FQE + 2-step imagined value (current scorer), L/F pools.
- `FQE_H0_L/F`: direct Twin-Q FQE ranking, no imagined rollout.
- `IQL_H2_L/F` and `IQL_H0_L/F`: same but using the IQL agent's own Q1/Q2.
- `FQE_H2_L_A/F_A`: same as FQE H=2, with `a_B` explicitly added to the candidate pool.

Candidate pools are the original 32 DDPM candidates; anchor is `a_B=π(s)`. The
non-anchor-pool variants never explicitly contain `a_B` (0% inclusion); Anchor
variants add it when missing. One episode per variant/start; 11 variants × 12 models
×64 starts = 8,448 episodes.

## Return results (mean over 6 seeds per task)

| Variant | Hopper | Walker2d |
|---|---:|---:|
| B | **3216.9** | **6044.6** |
| FQE_H2_L | 3061.6 | 6049.1 |
| FQE_H2_F | 1774.2 | 5917.1 |
| FQE_H0_L | 3199.3 | 6065.6 |
| FQE_H0_F | 2588.0 | 6019.0 |
| IQL_H2_L | 3003.4 | 6041.0 |
| IQL_H2_F | 1516.7 | 5995.1 |
| IQL_H0_L | 2963.7 | 6062.1 |
| IQL_H0_F | 1810.8 | 5857.1 |
| FQE_H2_L_A | 3047.2 | 6061.0 |
| FQE_H2_F_A | 1769.4 | 5928.2 |

### H=0 vs H=2 (WM contribution)

- Hopper F: FQE H0 **2588.0** vs H2 **1774.2** (+813.8); Walker F: **6019.0** vs **5917.1** (+101.9).
- Hopper L: 3199.3 vs 3061.6; Walker L: 6065.6 vs 6049.1.
- Direct-Q `H=0` is much better than 2-step WM on F, and L is nearly at B; **the 2-step world-model score is a major source of harm**, especially on Hopper.
- H0 full search still loses to B (Hopper 2588 vs 3217; Walker 6019 vs 6045), and H0 F loses to H0 L on Hopper; **proposal mismatch / OOD critic ranking remains** after removing WM.

### Scorer replacement (FQE vs IQL-Q)

- Hopper: IQL_H2_F 1516.7 < FQE_H2_F 1774.2; IQL_H0_F 1810.8 < FQE_H0_F 2588.0.
- Walker: IQL_H2_F 5995.1 < FQE_H2_F 5917.1; IQL_H0_F 5857.1 < FQE_H0_F 6019.0.
- IQL's own Q does not rescue F; in most cells it is worse. **FQE OOD extrapolation is not the sole cause**; the 2-step WM and proposal mismatch remain.
- FQE H0 is the best search scorer in these diagnostics; this matters for repair design.

### Anchor inclusion / override

- Original pools: **anchor-in-pool rate 0%** for both F and L; **override rate 100%**; selected action is always different from `a_B`.
- Selected distance `||a*−a_B||`: Hopper F ≈ 0.95 vs L ≈ 0.31; Walker F ≈ 0.83 vs L ≈ 0.34.
- Adding `a_B` alone (`_A`) changes returns only slightly: Hopper F_A 1769.4 vs F 1774.2; L_A 3047.2 vs L 3061.6; Walker F_A 5928.2 vs F 5917.1; L_A 6061.0 vs L 6049.1. **Anchor inclusion without a gate is not a repair**; the scorer still overrides it 85–99% of the time.
- Override rate is 1.0 on all non-anchor variants; `a_B` is never in the pool unless explicitly added.

### Uncertainty diagnostics (selected vs anchor)

| Task / variant | q-gap sel / anchor | WM spread sel / anchor | p_done sel / anchor |
|---|---:|---:|---:|
| Hopper FQE_H2_F | 0.770 / 0.633 | 0.0132 / 0.0095 | 3.36e-5 / 2.68e-5 |
| Hopper FQE_H2_L | 0.397 / 0.385 | 0.0091 / 0.0088 | 2.36e-5 / 2.48e-5 |
| Hopper FQE_H0_F | 0.425 / 0.564 | 0.0124 / 0.0095 | 2.96e-5 / 2.52e-5 |
| Walker FQE_H2_F | 2.421 / 1.686 | 0.0371 / 0.0262 | 3.01e-5 / 2.65e-4 |
| Walker FQE_H2_L | 1.615 / 1.465 | 0.0266 / 0.0243 | 2.68e-5 / 4.54e-5 |

- F selections are farther from `a_B` and have higher WM spread on both tasks. H2 F also has larger Q disagreement; H0 F does not (its Q gap can be lower than anchor), so Q-gap is not a universal gate signal.
- `p_done` is not consistently higher for bad F selections (Walker anchor p_done is higher); do not use `p_done` alone as a failure oracle.
- Early-fall oracle (events in episodes that terminated): F selections still have larger distance/spread and higher Q gap under H2; see `mechanism_summary.json` `oracle_early_fall`.

## Reading

1. **The 2-step WM is a major harm amplifier at 200k**: removing it (H0) recovers +814 Hopper / +102 Walker on F and brings H0 L close to B.
2. **Proposal/OOD ranking remains a second factor**: H0 F still loses to B and to H0 L on Hopper.
3. **Q-gap and done probability are not reliable universal gates**; WM spread and distance are stronger candidates, but H0 F has lower Q-gap than anchor.
4. **Anchor inclusion must be paired with a pessimistic gate**; adding `a_B` alone is overridden.
5. **Repair direction (Phase 3B-1)**: anchor-gated LCB using Twin-Q lower bound + WM spread (and caution on done), likely with H0 or a gated H2; validate on 200k standard/dense5/dense1 and 12k preservation. The full gate needs dev-seed tuning (84–89) and a holdout freeze (96–107).

## Files

```text
STAGE130_P2B2_RESULTS.md
docs/results/stage130_p2b2/mechanism_summary.json
docs/results/stage130_p2b2/mechanism_table.csv
scripts/stage130/mechanism_eval.py
scripts/stage130/mechanism_summarize.py
scripts/stage130/mechanism.sbatch
```

Stage 12.0 frozen numbers and paper draft remain unchanged.
