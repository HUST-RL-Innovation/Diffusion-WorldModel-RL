# Stage 13.1 medium-replay split/IQL 2×2 diagnostic — Hopper seed 84

2026-12-27 · single-seed diagnostic; pre-registered in
[STAGE131_MR_2X2_PROTOCOL.md](STAGE131_MR_2X2_PROTOCOL.md) · B = direct actor,
64 standard starts (650000–650063); no search.

## Result (Hopper seed 84, 200k IQL)

| Condition | Data | IQL β | B return | mean length | term rate |
|---|---|---:|---:|---:|---:|
| old_beta05 (existing) | old 402-episode chronological split | 0.5 | 814.5 | 303.5 | 96.9% |
| old_beta3 (new) | old split | 3.0 | **1186.5** | 360.5 | 100.0% |
| fixed_beta05 (new) | fixed 2041-episode shuffled split | 0.5 | 699.7 | 234.8 | 95.3% |
| fixed_beta3 (new) | fixed split | 3.0 | **1050.6** | 323.2 | 100.0% |

Derived single-seed contrasts:
- β 0.5 → 3.0: old split **+372.0**; fixed split **+350.9**;
- old → fixed split: β0.5 **−114.7**; β3 **−135.9**.

## Reading

- **IQL β matters strongly**: β=3.0 improves Hopper B by ~350–372 points in both
  splits. This is consistent with the user audit: β=0.5 behaves near BC, whereas
  standard IQL uses β=3.0.
- **The fixed split alone does not raise B** in this single seed; it is actually
  slightly worse. The user audit's warning is confirmed: the split bug is real
  (2041 vs 402 episodes; train/val means 462 vs 512 after fixed shuffle instead of
  441 vs 870), but "split alone explains the low score" is not supported.
- **Even fixed_beta3 is 1050.6, far below the literature IQL Hopper MR ~2500–3000.**
  So other implementation factors remain (reward normalization, IQL objective/BC
  weighting, advantage normalization, data processing). Do not claim literature-level
  MR baseline yet; do not attribute all failure to one bug.
- This is a single-seed diagnostic; no significance. No new holdout; no method
  conclusion from MR yet.

## Files

```text
STAGE131_MR_2X2_RESULTS.md
docs/results/stage131_mr2x2/{eval_old_beta05,eval_old_beta3,eval_fixed_beta05,eval_fixed_beta3}.json
docs/results/stage131_mr2x2/fixed_manifest.json
checkpoints/stage131_mr2x2/iql_hopper_s84_*.pt
```
