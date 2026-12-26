# Stage 13.0 Gate 2 — holdout 96–107 result

2026-12-26 · pre-registered in [STAGE130_GATE2_PROTOCOL.md](STAGE130_GATE2_PROTOCOL.md) before
seeing holdout results · 12 seeds (96–107) ×2 tasks = 24 models · 64 starts

## Verdict

**GATE 2 PASS (safety).** `G0_L + cap2` satisfies the pre-registered non-inferiority
criteria on standard, dense5 and dense1 for both Hopper and Walker2d. It is **not**
a strong pass: no standard/dense5 contrast has a 95% CI lower bound above zero. The
defensible claim is **no collapse / no significant loss** with small positive point
estimates in most cells; no claim of significant positive gain.

## Holdout model bundle

Fresh seeds 96–107: IQL 200k, Twin-Q FQE 100k, done WM 30k, DDPM 50k; 24 models.
All components trained; no dev models or checkpoints reused. Same 64 test starts
(650000–650063), same standard/dense5/dense1 protocols as Gate 1 and dev.

Frozen primary candidate: **G0_L + cap2** — H=0 direct Twin-Q lower bound, nearest-4
proposals plus `a_B`, uncertainty gate (τ=0.10, κ_s=1.05, κ_q=1.25, δ=1e-5), max 2
overrides/episode.

## Holdout results (Δ vs B, paired bootstrap 20,000 resamples over 12 models ×64 starts)

B returns: Hopper **2837.5**, Walker **6039.7**.

| Protocol | Variant | Hopper Δ vs B [95% CI] | Walker Δ vs B [95% CI] | override rate H/W |
|---|---|---:|---:|---:|
| standard | **G0_L + cap2** | **−0.7 [−82.1, 79.0]** | **+7.8 [−20.7, 44.8]** | 11.7% / 11.1% |
| standard | G0_F + cap2 | +22.9 [−79.2, 140.7] | +8.7 [−19.8, 44.9] | 9% / 9% |
| standard | G2_L + cap2 | −8.7 [−83.7, 67.3] | +15.1 [−11.3, 48.3] | 10% / 11% |
| standard | G2_F + cap2 | −34.7 [−104.2, 30.1] | +13.8 [−8.4, 45.0] | 6% / 6% |
| dense5 | **G0_L + cap2** | **+0.1 [−86.3, 88.2]** | **+12.8 [−15.4, 49.1]** | 1.6% / 1.0% |
| dense5 | G0_F + cap2 | +6.1 [−94.7, 123.2] | +12.5 [−14.4, 47.7] | 2% / 1% |
| dense5 | G2_L + cap2 | −15.2 [−96.4, 65.0] | +8.6 [−27.2, 46.0] | 2% / 1% |
| dense5 | G2_F + cap2 | −61.8 [−143.7, 14.1] | +6.1 [−25.9, 39.0] | 1% / 2% |
| dense1 | **G0_L + cap2** | **+22.5 [−60.6, 113.3]** | **−2.4 [−53.2, 40.2]** | 0.31% / 0.20% |
| dense1 | G0_F + cap2 | +10.6 [−74.6, 103.0] | −2.8 [−48.8, 41.3] | 0.2% / 0.2% |
| dense1 | G2_L + cap2 | +28.3 [−41.3, 103.3] | +6.3 [−27.3, 44.7] | 0.2% / 0.2% |
| dense1 | G2_F + cap2 | +34.1 [−49.2, 126.1] | −17.1 [−56.6, 20.3] | 0.1% / 0.1% |

## Gate 2 checklist (pre-registered)

| Criterion | Hopper | Walker | Result |
|---|---|---|---|
| Standard d ≥ −20 and CI lo ≥ −100 | d=−0.7, lo=−82.1 | d=+7.8, lo=−20.7 | PASS |
| Dense5 d ≥ −20 and CI lo ≥ −100 | d=+0.1, lo=−86.3 | d=+12.8, lo=−15.4 | PASS |
| Dense1 d ≥ −50 and CI lo ≥ −150 | d=+22.5, lo=−60.6 | d=−2.4, lo=−53.2 | PASS |
| No catastrophic dense1 d ≥ −100 | +22.5 | −2.4 | PASS |
| Strong pass: ≥1 standard/dense5 CI lo > 0 | none | none | **not met** |

**GATE 2 = PASS (safety), not STRONG PASS.** Follow the roadmap to Phase 3B-2
breadth (HalfCheetah-v5, medium-replay, TD3+BC) before any superiority claim.
The holdout confirms the dev finding that the gate removes dense1 collapse; the
positive point estimates at standard/dense5 are small and not significant.

## Files

```text
STAGE130_GATE2_RESULTS.md
docs/results/stage130_p3b1_holdout/{200k_standard,200k_dense5,200k_dense1}.json
docs/results/stage130_p3b1_holdout/repair_bootstrap.json
runs/stage130_repair_holdout/...
```
