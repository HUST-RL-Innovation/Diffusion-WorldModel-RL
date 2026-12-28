# Stage 13.2 Phase A1 — pre-registered holdout dose-causal results

2026-12-28 · Hopper/Walker IQL · holdout seeds **96–107** (12 unseen seeds ×2 tasks,
24 models) · 64 starts/model · protocol [STAGE132_HOLDOUT_PROTOCOL.md](STAGE132_HOLDOUT_PROTOCOL.md)
· code hashes locked at protocol commit `7dff1c0`.

## Verdict

**The causal effects replicate on the unseen 12-seed holdout.** Of the 10
pre-registered endpoint tests (2 tasks ×5), **8 pass Holm-Bonferroni**:

- Hopper: repeated exposure `F16−F1 = −770.3`, anchor `A16−B = −721.4`,
  selection-pressure `G4_true4−F16 = +625.1` are significant;
  `L16−G4 = +145.6` is significant raw (p=0.046) but not after Holm (p=0.093);
  `Burst−F16s5 = −86.3` is not significant.
- Walker: all five incl. exposure −1135.8, anchor −1175.4, selection +803.2,
  locality +284.6, spacing −689.9 are Holm-significant.

## Primary endpoints (paired bootstrap 20,000; Holm family = 10 tests)

| Task | Contrast | Mean Δ [95% CI] | p_boot | Holm p | Holm sig |
|---|---|---:|---:|---:|---|
| Hopper | F16−F1 (exposure) | **−770.3 [−1171.8, −427.2]** | 5e−05 | 0.0005 | **yes** |
| Hopper | A16−B (anchor) | **−721.4 [−1151.7, −361.2]** | 5e−05 | 0.0005 | **yes** |
| Hopper | G4_true4−F16 (K 32→4) | **+625.1 [331.4, 966.2]** | 5e−05 | 0.0005 | **yes** |
| Hopper | L16−G4_true4 (locality) | +145.6 [2.6, 298.0] | 0.0463 | 0.0926 | no |
| Hopper | Burst−F16s5 (spacing) | −86.3 [−477.6, 323.9] | 0.6591 | 0.6591 | no |
| Walker | F16−F1 (exposure) | **−1135.8 [−1639.8, −707.1]** | 5e−05 | 0.0005 | **yes** |
| Walker | A16−B (anchor) | **−1175.4 [−1598.3, −799.2]** | 5e−05 | 0.0005 | **yes** |
| Walker | G4_true4−F16 (K 32→4) | **+803.2 [437.1, 1233.7]** | 5e−05 | 0.0005 | **yes** |
| Walker | L16−G4_true4 (locality) | **+284.6 [131.0, 466.4]** | 0.0003 | 0.0009 | **yes** |
| Walker | Burst−F16s5 (spacing) | **−689.9 [−1037.2, −396.5]** | 5e−05 | 0.0005 | **yes** |

## Arm means (64 starts ×12 models)

| Arm | Hopper | Walker |
|---|---:|---:|
| B | 2837.5 | 6039.7 |
| F1 | 2888.3 | 6018.4 |
| F16 | 2118.0 | 4882.6 |
| A16 | 2116.1 | 4864.3 |
| F16s5 | 2754.2 | 5972.1 |
| G4_true4 | 2743.1 | 5685.8 |
| L16 | 2888.7 | 5970.4 |
| Burst | 2667.9 | 5282.3 |

## Additional observations

- **G4_true4 uses truly 4 DDPM samples** (not a subset of 32). It recovers
  +625/+803 over F16 while using 8× fewer samples. However measured decision
  latency was only **3.97 vs 5.90 ms per call** (~1.5× faster), not 8× — network/FQE
  overhead dominates; report honestly. Total decision time per episode 63.3 vs
  94.1 ms.
- State-trace means do not show large posture divergence (Hopper mean height/angle
  similar across arms); early termination and selection pressure are better
  indicators. Full trace CSV is in `docs/results/stage132_holdout/trace.csv`.
- **Normative conclusions** (dev + holdout): repeated exposure and naive anchor
  inclusion collapse; reducing selection pressure K is a large causal lever on both
  tasks; locality and temporal spacing add significant protection primarily on
  Walker; Hopper spacing is not significant at this endpoint.
- This is the pre-registered holdout analysis; no endpoint/arm was changed. Do not
  call `G4_true4` a speed win beyond measured ~1.5×.

## Files

```text
STAGE132_HOLDOUT_PROTOCOL.md
STAGE132_HOLDOUT_RESULTS_A1.md
docs/results/stage132_holdout/{endpoints,arms,trace,integrity,descriptive_paired}.csv
runs/stage132_holdout/{dose_causal,summary}/...
```
