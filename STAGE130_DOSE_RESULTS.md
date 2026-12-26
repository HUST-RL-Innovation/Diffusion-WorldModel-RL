# Stage 13.0 Phase 2B-2b — convergence dose–response (12k → 200k)

2026-12-26 · 6 seeds 84–89 per point (12 models) · same done-head WM and DDPM · standard protocol

## Result (6-seed subset)

| IQL steps | Hopper B | Hopper L | Hopper F | F-wins | F−L | LF32−Shuffle | Walker B | Walker L | Walker F | F-wins | F−L | LF32−Shuffle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12k | 983.6 | 1113.5 | 1037.4 | 2/6 | −76.1 | +103.3 | 2620.0 | 2773.2 | 2223.1 | 0/6 | −550.1 | 0.0 |
| 25k | 2861.4 | 2496.3 | 1180.6 | 0/6 | −1315.7 | 0.0 | 3475.9 | 3494.8 | 2919.4 | 1/6 | −575.4 | +69.1 |
| 50k | 3101.0 | 2866.9 | 1341.0 | 0/6 | −1525.9 | 0.0 | 5441.9 | 5604.5 | 5146.1 | 2/6 | −458.4 | +81.4 |
| 100k | 2856.7 | 2755.6 | 1322.9 | 0/6 | −1432.7 | 0.0 | 5864.9 | 5956.8 | 5781.5 | 2/6 | −175.3 | 0.0 |
| 200k | 3216.9 | 3061.6 | 1774.2 | 0/6 | −1287.4 | 0.0 | 6044.6 | 6049.2 | 5917.1 | 2/6 | −132.1 | +43.1 |

(12k and 200k are restricted to the same 6 seeds for comparability. The full 12-seed
12k result passes H1/H2: Hopper 6/12 F-wins, F−L +59.2, LF32−Shuffle +128.59 [45.09,
192.91]; Walker 3/12, F−L −377.8, +157.18 [0.00, 287.20]. The 6-seed 12k subset is
noisier: Hopper 2/6, Walker 0/6. 25k/50k/100k are only 6 seeds.)

## Reading

- **Hopper**: B rises from 984 to ~2.9–3.2k by 25k. The Hopper F-benefit/handoff is
  already gone at **25k**: F−L drops from −76 (12k subset; full 12k +59) to −1316;
  F-wins 0/6 at every point ≥25k, LF32−Shuffle 0. The loss is not specific to 200k;
  it appears between 12k and 25k.
- **Walker**: F−L improves gradually with training: −550 → −575 → −458 → −175 → −132;
  F-wins 0 → 1 → 2 → 2 → 2. F remains harmful relative to L/B, but the magnitude of
  harm shrinks with convergence.
- This supports the Phase 2B conclusion that the Stage 12.0 full-vs-local
  heterogeneity is tied to a weak/under-trained actor. In Hopper the transition is
  sharp and early; Walker changes more gradually.
- The 6-seed dose points do not have CIs; treat 25k–100k as trend evidence, not precise
  thresholds. The 12k-full vs 200k-full comparison remains the pre-registered anchor.

## Files

```text
STAGE130_DOSE_RESULTS.md
docs/results/stage130_dose/dose_summary.json
scripts/stage130/dose_summarize.py
```
