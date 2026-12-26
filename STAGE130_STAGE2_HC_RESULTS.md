# Stage 13.0 Phase 3B-2 — HalfCheetah medium results (dev seeds 84–89)

2026-12-27 · 6 seeds · D4RL v2 HalfCheetah medium · RATSB2 β=0.6 · pre-registered in
[STAGE130_STAGE2_HC_PROTOCOL.md](STAGE130_STAGE2_HC_PROTOCOL.md)

## Verdict

**No early-termination task:** dense1 does **not** show reverse scaling; instead
RATSB2 gives a statistically positive gain at dense1 (**+125.0 [99.4, 150.9]**, 6/6
wins). Standard is −11.9 [−39.8, 17.1] (safe/no loss), dense5 is +17.2 [−17.4, 50.9].
This supports the interpretation that termination amplification is a major part of
the dense1 Hopper collapse; after removing falls, more search can help rather than
hurt.

## Models / data

D4RL v2 `halfcheetah_medium-v2.hdf5` (900k train +100k val; obs 17 / action 6).
Fresh seeds 84–89: IQL 200k, done WM 30k, DDPM 50k, 5-member FQE 100k. B = 5057.9.
No HalfCheetah-specific tuning: β=0.6, cooldown 5, TR+DDPM, DDPM budget 2.
`p_done` is uninformative (no early termination); only WM spread filters.

## Results (Δ vs B; paired bootstrap 20,000; 6 models ×64 starts)

| Protocol | Hopper/HC Δ [95% CI] | wins | override | cooldown skips | calls |
|---|---:|---:|---:|---:|---:|
| standard | −11.9 [−39.8, 17.1] | 3/6 | 25.9% | 7.5 | 8.5 |
| dense5 | +17.2 [−17.4, 50.9] | 4/6 | 13.5% | 77.6 | 119.8 |
| dense1 | **+125.0 [99.4, 150.9]** | **6/6** | 11.2% | 351.1 | 633.8 |

## Reading

- **Standard**: RATSB2 is no worse than B (CI lower −39.8 > −100), point −11.9;
  single-peak medium has little headroom, consistent with the medium result.
- **Dense5 / dense1**: increasing search density does not collapse; dense1 gives
  +125 (CI lower 99.4, 6/6 seeds positive). With no fall termination, repeated
  low-noise improvements accumulate positively.
- **Mechanism**: In Hopper/Walker, early termination amplifies a wrong step into a
  catastrophic loss; HalfCheetah removes that amplifier, and RATSB2's local-TR
  candidates + bounded DDPM produce net benefit. This is consistent with P0-1
  (Hopper F−L almost entirely length) and the Stage 1 WM/DDPM diagnosis.
- Caveat: 6-seed dev only, no holdout; HalfCheetah has no medium-replay; TD3+BC and
  gate cross-algorithm verification remain open. The HalfCheetah positive dense1
  result was not pre-registered as a required pass/fail outcome (only predictions).

## Files

```text
STAGE130_STAGE2_HC_RESULTS.md
STAGE130_STAGE2_HC_PROTOCOL.md
docs/results/stage130_rats_hc/{200k_standard,200k_dense5,200k_dense1}.json
runs/stage130_rats_hc/...
checkpoints/stage130_{hc,ens_hc}/...
```
