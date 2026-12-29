# Stage 13.3 Step 1.3 — failure dynamics from existing traces

2026-12-29 · no new simulation · Family A holdout raw (5 cells, 96–107, 768
starts/cell) + A3 no-termination raw (dev 84–89, 6 seeds) · script
`scripts/stage130/analyze_failure_dynamics.py` ·
`docs/results/stage133_dynamics/*.csv`.

## 1. Per-step survival and posture (Family A, k=0..25 after intervention)

- **Hopper IQL F16**: survival 1.00 at k=0 → 0.96 at k=7 → 0.86 at k=15 →
  0.85 at k=25; p90 |angle| rises to 0.18 at k=7 (B 0.15). G4_true4: survival
  0.98 at k=25; L16: 1.00; F16s5: 1.00. The failure emerges within the 25-step
  window for Hopper.
- **Walker IQL / TD3**: survival is still ≈1.00 at k=25 for all arms (episodes
  are long); Walker's collapse appears later. Angle p90: F16 0.87 at k=25 vs
  B 0.67 / L16 0.71 (IQL), i.e. divergence exists but the 25-step window does
  not capture the health-loss timing.
- **HalfCheetah**: survival 1.00 and p90 |angle| ≈0.2 across arms; no early
  failure signal.
- **A3 no-termination**: within k≤25, health survival is 1.00 for every arm;
  unhealthy states occur later. Across the full episode:
  - Walker: ever-unhealthy fraction B .021, F16 .151, G4 .039, L16 .013,
    Burst .120; mean unhealthy steps B 4.3, F16 91.0.
  - Hopper: ever-unhealthy B .219, F16 .466, G4 .227, L16 .227; mean unhealthy
    steps B 112, F16 200.
  Thus **Walker physical failure is delayed beyond the 25-step trace window**;
  future traces must cover the full episode to locate its time constant.

## 2. First-decision overestimation (F1 vs B; 768 pairs/cell)

| Cell | pred_gain mean | observed first gain | observed discounted F1−B | pred>0 | obs<0 among pred>0 | pred positive gain mean → observed |
|---|---:|---:|---:|---:|---:|---:|
| HalfCheetah IQL | 2.02 | +0.013 | **+0.076** | 84.9% | 47.7% | 2.48 → +0.37 |
| Hopper IQL | 0.62 | +0.011 | **−0.085** | 100% | 51.4% | 0.62 → −0.09 |
| Hopper TD3 | 0.63 | +0.009 | **−0.125** | 100% | 53.3% | 0.63 → −0.12 |
| Walker IQL | 3.64 | −0.002 | **−2.19** | 99.5% | 55.6% | 3.66 → −2.20 |
| Walker TD3 | 3.32 | −0.006 | **−3.61** | 99.5% | 63.4% | 3.34 → −3.62 |

- Termination cells: FQE predicts a positive first-step gain in **99.5–100%** of
  states, while the mean observed *discounted* first-decision gain is negative
  (−0.085 to −3.61). HC is the only cell with positive observed mean (+0.076;
  predicted 2.02).
- **Important nuance:** the sign-error rate among predicted-positive states is
  **51–63%**, not >95% as previously predicted. The overestimation is large in
  mean magnitude, and termination-cell means are negative, but it is not "almost
  always wrong" at the single-discounted-gain level. Do not repeat the earlier
  "97–99.7% 误判" claim without re-deriving its metric.
- HC's predicted positive fraction is 84.9% (lower than termination cells),
  consistent with weaker systematic optimism there.

## 3. Boundary interpretation

- `h_data == 0` is **not sufficient** for safety (A3 Walker still loses ~−687),
  and the trace shows Walker's physical failure is delayed relative to Hopper's
  termination-window failure. The cleaner boundary is an **irreversible
  loss-of-stability basin** / posture divergence, with termination as a
  secondary amplifier.
- HR-Search (`h_data==0 → F_H0`) should be presented as a diagnostic heuristic
  and explicitly invalidated by A3 Walker; not as a universal method.
- The 26-step trace is sufficient for Hopper but **truncates Walker dynamics**;
  next trace capture should extend to full episode with health flags.

## Files

```text
STAGE133_DYNAMICS_RESULTS.md
docs/results/stage133_dynamics/{family_a_dynamics,a3_health_survival,first_decision_overestimation}.csv
scripts/stage130/analyze_failure_dynamics.py
```
