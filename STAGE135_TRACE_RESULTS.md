# Stage 13.5 Task 2 — full-horizon Hopper/Walker failure dynamics

2026-12-30 · new trace runs, no retraining · Holdout IQL 96–107 (`holdout`)
and A3 no-termination dev 84–89 (`a3`) · trace every 2 steps through k=200,
then every 10 steps to episode end, plus final step · exact first-unhealthy
step and unhealthy count · 64 starts/model per seed.

## Why rerun

Stage 13.3 Step 1.3 only stored k=0..25. Hopper failure was visible in that
window, Walker survival was still ~1.0 at k=25, and the Walker collapse timing
was left censored. The full traces below remove this cutoff.

## Summary (means over 768 starts/cell for Holdout; 384 for A3)

### Holdout (episodes terminate on unhealthy)

| Cell | Arm | Mean length | Terminated | Ever unhealthy | Median first-unhealthy |
|---|---|---:|---:|---:|---:|
| Hopper | B | 767.0 | 0.43 | 0.435 | 430.0 |
| Hopper | R16 | 773.2 | 0.43 | 0.426 | 435.0 |
| Hopper | F16_mean | 577.8 | 0.60 | 0.604 | 350.5 |
| Hopper | F16_lcb2 | 706.6 | 0.47 | 0.469 | 414.5 |
| Hopper | A16_lcb2 | 709.0 | 0.46 | 0.465 | 414.0 |
| Walker | B | 997.4 | 0.01 | 0.008 | 619.5 |
| Walker | R16 | 867.4 | 0.15 | 0.146 | 7.0 |
| Walker | F16_mean | 843.9 | 0.20 | 0.195 | 139.5 |
| Walker | F16_lcb2 | 950.6 | 0.06 | 0.061 | 132.0 |
| Walker | A16_lcb2 | 940.0 | 0.08 | 0.077 | 136.0 |

### A3 no-termination (dev 84–89; health survival over 1,000 steps)

| Cell | Arm | Ever unhealthy | Mean unhealthy steps | Median first-unhealthy |
|---|---|---:|---:|---:|
| Hopper | B | 0.219 | 112.0 | 460.5 |
| Hopper | F1 | 0.211 | 107.8 | 449.0 |
| Hopper | F16 | 0.466 | 200.2 | 278.0 |
| Hopper | A16 | 0.456 | 194.2 | 289.0 |
| Hopper | G4_true4 | 0.227 | 114.3 | 444.0 |
| Hopper | L16 | 0.227 | 116.6 | 461.0 |
| Hopper | F16s5 | 0.284 | 167.8 | 377.0 |
| Hopper | Burst | 0.255 | 115.5 | 407.0 |
| Walker | B | 0.021 | 4.3 | 809.0 |
| Walker | F1 | 0.000 | 0.0 | — |
| Walker | F16 | 0.151 | 91.0 | 143.5 |
| Walker | A16 | 0.143 | 83.5 | 142.0 |
| Walker | G4_true4 | 0.039 | 24.6 | 137.0 |
| Walker | L16 | 0.013 | 4.2 | 622.0 |
| Walker | F16s5 | 0.018 | 6.2 | 830.0 |
| Walker | Burst | 0.120 | 69.5 | 168.0 |

## Survival/posture reading

- **Hopper F16 failure is early and cumulative**: holdout survival is already
  0.85 at k=50 (B 1.00), 0.76 at k=300, 0.40 at k=900; A3 health survival is
  0.83 at k=50 and 0.53 at k=900. Intervention onset is inside the old k=25
  window.
- **Walker F16 failure is later and rarer, but real**: Holdout survival is
  0.99 at k=50, 0.96 at k=100, 0.90 at k=140, 0.85 at k=200, then plateaus
  near 0.81; B stays ≥0.99. A3 health survival is 0.98 at k=100, 0.93 at k=140,
  0.91 at k=200, 0.85 at k=900. Thus the Stage 13.3 claim that Walker onset is
  missed by a 25-step window is confirmed; however, **Walker's failure is not
  simply “later than Hopper's” in every summary**: its ever-unhealthy fraction
  is smaller (~20% vs ~60%), while the median first-unhealthy time among failures
  is earlier (~140 vs ~350) because Hopper has a broad mixture of early and late
  failures. Use the full curves rather than a single median/late-window claim.
- **R16 is not a benign control on Walker**: Holdout R16 survival drops to 0.88
  by k=50 (median first-unhealthy 7 among failures, 14.6% ever unhealthy),
  although its mean length (867) and final survival (0.85) are better than
  F16_mean's 0.81. Reseeding with a diffusion proposal can trigger early
  instability in a subset of Walker starts.
- **A3 no-terminate controls**: F16/A16 are consistently worst on both tasks;
  L16 and F16s5 stay close to B; G4 is intermediate; Burst is harmful on Walker
  (mean 69.5 unhealthy steps, median 168). This supports the spacing/locality
  account rather than “any diffusion action is harmful”.
- The old k=25 trace should not be used to claim Walker has no dynamics; the
  full curves are the new Fig. 3 source. Posture p90 curves are in the figure
  and CSV; Hopper p90 |angle| rises early, while Walker p90 |angle| is noisy
  because most episodes never become unhealthy and angle is not a clean
  predictor for the rarer Walker collapse.

## Files

```text
STAGE135_TRACE_RESULTS.md
scripts/stage130/full_horizon_trace.py
scripts/stage130/full_horizon_trace.sbatch
scripts/stage130/full_horizon_trace_summary.py
scripts/stage130/plot_full_horizon_trace.py
docs/results/stage135_trace/{full_horizon_holdout_curves,full_horizon_a3_curves,full_horizon_summary}.csv
docs/results/stage135_trace/full_horizon_trace.png
runs/stage135_trace/{holdout,a3}/raw/...
```
