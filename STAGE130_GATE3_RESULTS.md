# Stage 13.0 Gate 3 holdout result — RATSB2 on seeds 96–107

2026-12-26 · pre-registered in [STAGE130_GATE3_PROTOCOL.md](STAGE130_GATE3_PROTOCOL.md)
before holdout RATS results · 12 seeds 96–107 ×2 tasks · 24 models · 64 starts

## Verdict

**GATE 3 SAFETY-ONLY.** RATSB2 (β=0.6, cooldown 5, global-DDPM override budget 2)
passes every pre-registered non-inferiority / no-collapse criterion on holdout
standard, dense5 and dense1 for both tasks. It does **not** meet the positive-gain
criterion: no standard/dense5 contrast has a 95% CI lower bound above zero.

## Frozen candidate

RATS with global-DDPM budget: anchor + 8×N(0.05²) + 8×N(0.15²) + 16 DDPM candidates;
5-member FQE integrated `μ−βσ`; WM spread/done safety filter before argmax;
`LCB(a*) > UCB(a_B)`; cooldown 5; β=0.6 for both tasks; local-TR overrides
unrestricted; DDPM overrides ≤2 per episode. Fresh holdout 5-member FQE ensembles
were trained on the holdout actors (100k each; 24 models) — no dev model was used.

## Holdout result (RATSB2 β=0.6 Δ vs B; paired bootstrap 20,000; 12 models ×64 starts)

B returns: Hopper **2837.5**, Walker **6039.7** (same as Gate 2 holdout).

| Protocol | Hopper Δ vs B [95% CI] | Walker Δ vs B [95% CI] | wins H/W |
|---|---:|---:|---:|
| standard | **+78.5 [−15.5, 179.2]** | **+6.8 [−34.0, 47.3]** | 8/12, 5/12 |
| dense5 | **+3.9 [−94.7, 102.4]** | **+13.7 [−20.7, 49.5]** | 6/12, 8/12 |
| dense1 | **+94.5 [−129.8, 330.2]** | **+0.7 [−37.5, 36.7]** | 7/12, 6/12 |

Bootstrap: 20,000 resamples over 12 models ×64 starts; 95% percentile intervals.

## Gate 3 checklist

| Criterion | Hopper | Walker | Result |
|---|---|---|---|
| standard d ≥ −20 and CI lo ≥ −100 | +78.5, lo −15.5 | +6.8, lo −34.0 | PASS |
| dense5 d ≥ −20 and CI lo ≥ −100 | +3.9, lo −94.7 | +13.7, lo −20.7 | PASS |
| dense1 d ≥ −50 and CI lo ≥ −150 | +94.5, lo −129.8 | +0.7, lo −37.5 | PASS |
| no catastrophic dense1 d ≥ −100 | +94.5 | +0.7 | PASS |
| positive: at least one standard/dense5 CI lo > 0 | none | none | not met |

**GATE 3 = SAFETY-ONLY** (not PASS, not FAIL): safe monotonic repair is supported;
a positive-gain claim is not.

## Comparison with Gate 2 holdout (G0_L + cap2, same 96–107 models)

| Protocol | G0_L+cap2 Δ H/W | RATSB2 Δ H/W |
|---|---:|---:|
| standard | −0.7 / +7.8 | **+78.5 / +6.8** |
| dense5 | +0.1 / +12.8 | +3.9 / +13.7 |
| dense1 | +22.5 / −2.4 | **+94.5 / +0.7** |

RATSB2 improves Hopper standard and dense1 point estimates relative to G0_L+cap2
while preserving both-task safety; Walker is comparable. Neither method reaches a
significant positive gain on the holdout.

## Caveats

- The Stage 1 Z-score stop rule remains: Hopper 12k vs 200k Z separation was not
  achieved; the holdout result does not validate the pure SNR-separation hypothesis.
  The global-DDPM proposal budget is a new component beyond the original RATS
  protocol; local TR overrides remain active, so this is not the old total cap2.
- Medium-replay and HalfCheetah Minari data could not be downloaded (HuggingFace
  timeout; mirror HTTP 429; `mujoco/hopper/medium-replay` version not found), so
  Phase 3B-2 breadth (medium-replay, HalfCheetah, TD3+BC) and a positive-gain claim
  remain open.
- All dev/holdout protocols and seeds are now used; any further Gate 3 claim requires
  a new frozen holdout or new tasks, not reusing 96–107.

## Files

```text
STAGE130_GATE3_RESULTS.md
STAGE130_GATE3_PROTOCOL.md
docs/results/stage130_rats_holdout/{200k_standard,200k_dense5,200k_dense1}.json
runs/stage130_rats_holdout/...
checkpoints/stage130_ens_holdout/fqe_*.pt  (24 × 5-member ensembles)
```
