# Stage 13.0 Phase 3B-1 — Anchor-gated LCB repair (dev seeds 84–89)

2026-12-18 · 6 seeds ×2 tasks · 12 models · 200k and 12k actors · no retraining

## Design

A candidate pool always contains `a_B=π(s)`. A candidate `a*` overrides `a_B` only if

```text
J(a*) − J(a_B) > τ
WM spread(a*) ≤ κ_s · WM spread(a_B)
|Q1−Q2|(a*) ≤ κ_q · |Q1−Q2|(a_B) + ε_q
p_done(a*) ≤ p_done(a_B) + δ_done
```

Default dev settings (not yet frozen for holdout): τ=0.10, κ_s=1.05, κ_q=1.25,
δ_done=1e-5. `G0_*` uses direct Twin-Q `H=0`; `G2_*` uses 2-step WM `H=2`.
`_F` uses full pool; `_L` uses nearest 4 plus anchor. The same 64 starts and
200k/12k model bundles are used as in Gate 1; no retraining.

## 200k standard (12 models; B = 3216.9 Hopper / 6044.6 Walker)

| Variant | Hopper | Δ vs B | Walker | Δ vs B | override |
|---|---:|---:|---:|---:|---:|
| B | 3216.9 | 0 | 6044.6 | 0 | — |
| G0_F | 3246.2 | +29.3 | 6048.4 | +3.8 | 12% |
| G0_L | **3269.5** | **+52.6** | 6057.8 | +13.2 | 21% |
| G2_F | 3213.7 | −3.2 | 6044.0 | −0.6 | 5% |
| G2_L | 3202.5 | −14.4 | 6057.4 | +12.8 | 17% |

## 200k dense5 (B = 3216.9 / 6044.6)

| Variant | Hopper Δ | Walker Δ | override |
|---|---:|---:|---:|
| G0_F | +7.7 | +17.8 | 17% / 12% |
| G0_L | **+31.0** | **+20.5** | 36% / 22% |
| G2_F | −68.1 | +9.0 | 11% / 6% |
| G2_L | −55.3 | +27.8 | 26% / 18% |

H0 gating is safe and slightly positive under dense5; H2 gating is not safe on Hopper.

## 12k preservation (B = 983.6 Hopper / 2620.0 Walker)

| Variant | Hopper | Δ vs B | Walker | Δ vs B |
|---|---:|---:|---:|---:|
| B | 983.6 | 0 | 2620.0 | 0 |
| G0_F | **1129.1** | **+145.5** | **2706.2** | **+86.2** |
| G0_L | 1105.7 | +122.1 | 2626.7 | +6.7 |
| G2_F | 1094.8 | +111.2 | 2675.2 | +55.2 |
| G2_L | 1041.0 | +57.4 | 2651.1 | +31.1 |

All gated variants preserve positive gains over B at 12k; G0_F is the strongest at 12k.

## 200k dense1 (B = 3216.9 / 6044.6)

| Variant | Hopper | Δ vs B | Walker | Δ vs B | override |
|---|---:|---:|---:|---:|---:|
| G0_F | 2706.6 | **−510.3** | 6053.2 | +8.6 | 21% / 13% |
| G0_L | 3114.8 | **−102.1** | 6071.9 | +27.3 | 37% / 24% |
| G2_F | 2829.4 | −387.5 | 6029.7 | −14.9 | 11% / 6% |
| G2_L | 2671.8 | −545.1 | 6079.3 | +34.7 | 28% / 18% |

**Gate 2 is not yet passed.** Walker dense1 is safe/positive, and standard/dense5 are
safe, but Hopper dense1 still loses to B (best G0_L −102.1). The default gate allows
37% overrides at dense1; repeated small overrides still accumulate into a Hopper
collapse. A stricter gate / explicit per-episode override budget is required.
`200k_dense1_cap2` (max 2 overrides per episode) is complete below; no holdout has
been touched.

## Override-budgeted gate (max 2 overrides per episode)

The same gate, with at most 2 accepted overrides per episode. Override rates drop to
0.1–0.2% at dense1 and 0.7–1.0% at dense5.

| Condition | Variant | Hopper Δ vs B | Walker Δ vs B | Hopper Δ vs B (default gate) | Walker Δ vs B (default gate) |
|---|---|---:|---:|---:|---:|
| 200k standard | G0_F | +12.0 | +6.9 | +29.3 | +3.8 |
| 200k standard | **G0_L** | **+25.9** | **+1.6** | +52.6 | +13.2 |
| 200k standard | G2_L | −9.6 | +16.7 | −14.4 | +12.8 |
| 200k dense5 | G0_F | +25.6 | +20.7 | +7.7 | +17.8 |
| 200k dense5 | **G0_L** | **+33.4** | **+1.5** | +31.0 | +20.5 |
| 200k dense5 | G2_L | −3.2 | +14.8 | −55.3 | +27.8 |
| 200k dense1 | G0_F | −18.1 | −14.1 | −510.3 | +8.6 |
| 200k dense1 | **G0_L** | **−16.1** | **+4.7** | −102.1 | +27.3 |
| 200k dense1 | G2_L | +27.1 | +19.6 | −545.1 | +34.7 |
| 12k standard | G0_F | +75.5 | −30.7 | +145.5 | +86.2 |
| 12k standard | **G0_L** | **+15.7** | **+61.2** | +122.1 | +6.7 |
| 12k standard | G2_L | +22.0 | −112.2 | +57.4 | +31.1 |

**Provisional Gate 2 reading (dev only, 6 seeds):**

- The override budget **eliminates the dense1 collapse**: best candidate G0_L is
  −16.1 Hopper / +4.7 Walker vs B, versus −102.1 / +27.3 for the unbounded gate;
  all variants are within ±30 of B and no longer collapse by hundreds of points.
- **G0_L + cap2** is the current candidate: positive at 200k standard (+25.9/+1.6)
  and dense5 (+33.4/+1.5), within noise of B at dense1 (−16.1/+4.7), and positive
  at 12k (+15.7/+61.2). It gives up part of the 12k gain (default gate +122.1/+6.7)
  in exchange for safety at dense1.
- **G0_F + cap2** is positive at standard/dense5 but negative at dense1 and on 12k
  Walker; **G2_L + cap2** is good at dense1 but loses Hopper standard and 12k Walker.
- This is **provisional**: no bootstrap CIs on the cap2 contrasts, no holdout seeds
  (96–107), and no HalfCheetah / medium-replay / TD3+BC validation yet. Do not freeze
  G0_L + cap2 as a method claim until those run.
- The dose–response (25k/50k/100k) is still in progress; `100k` IQL is running and
  25k/50k FQE/evaluation are pending on the reduced node set.

### Bootstrap CIs for the cap2 candidate (paired models × starts, 20,000)

| Condition | G0_L Δ vs B [95% CI] | G0_F Δ vs B [95% CI] | G2_L Δ vs B [95% CI] |
|---|---:|---:|---:|
| Hopper 200k standard | +25.9 [−48.0, 125.9] | +12.0 [−59.7, 94.4] | −9.6 [−87.4, 64.6] |
| Walker 200k standard | +1.6 [−48.4, 77.5] | +6.9 [−41.0, 80.2] | +16.7 [−22.5, 98.6] |
| Hopper 200k dense5 | +33.4 [−46.0, 144.0] | +25.6 [−45.3, 120.0] | −3.2 [−83.0, 83.4] |
| Walker 200k dense5 | +1.5 [−47.9, 74.2] | +20.7 [−23.0, 97.9] | +14.8 [−26.1, 99.3] |
| Hopper 200k dense1 | −16.1 [−103.3, 58.6] | −18.1 [−115.9, 64.3] | +27.1 [−28.5, 106.1] |
| Walker 200k dense1 | +4.7 [−50.0, 86.7] | −14.1 [−82.9, 43.8] | +19.6 [−22.3, 102.6] |

All cap2 contrasts have intervals including zero. The defensible Gate 2 statement is
therefore **no collapse / no significant loss** (not a demonstrated positive gain):
G0_L + cap2 is within noise of B at dense1 and slightly positive in point estimates
at standard/dense5, while preserving positive 12k point estimates. A positive-gain
claim requires holdout seeds and more power.

## Reading

- **Anchor-gated H0 is the promising repair**: it is safe and marginally positive at
  200k standard/dense5, preserves large gains at 12k, and Walker dense1 is safe.
- **H2 gating is weaker** and unsafe on Hopper dense5; the 2-step WM remains a harm
  amplifier even with the gate.
- **Bounded overrides are necessary at dense1**: gate 37% overrides is too many for
  Hopper's 1000-step trajectory; capping overrides is the next test.
- Gate 2 currently **partial / fail**; no holdout and no cross-task/algorithm
  generalization yet.

## Files

```text
STAGE130_P3B1_RESULTS.md
docs/results/stage130_p3b1/{200k_standard,12k_standard,200k_dense5,200k_dense1}.json
scripts/stage130/{repair_eval.py,repair_summarize.py,repair.sbatch}
```
