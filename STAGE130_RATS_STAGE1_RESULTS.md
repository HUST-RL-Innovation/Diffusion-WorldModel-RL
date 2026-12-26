# Stage 13.0 RATS Stage 1 results (dev seeds 84–89)

2026-12-26 · dev only; holdout 96–107 untouched · 6 seeds ×2 tasks · 64 starts/protocol

## Verdict

**RATS core (local TR + DDPM pool) does NOT pass the planned Stage 1 safety test.**
At β=0.5 it restores strong gains on 12k and improves 200k standard, but **Hopper dense1
still collapses** (−408.4 at β=0.5; still −102.8 at β=2). Two further findings sharpen
the diagnosis:

1. **Proposal alignment (local trust-region, `TR` only) eliminates the dense1
   collapse** and improves 200k standard/dense5/dense1 (Hopper +72.2/+55.5/+9.9;
   Walker +1.9/+17.3/+40.7 at β=0.5). The **old DDPM proposals are the dense1
   culprit** (DDPM-only Hopper dense1 −426.0 at β=0.5; dense5 −135.2).
2. However, **TR-only loses the weak-policy (12k) gains**: Hopper +11.5, Walker +32.9
   vs DDPM +119.8/+77.4 and mixed RATS +121.1/+70.7. The intended “safe + headroom”
   combination is not achieved by a single global β or a fixed pool.
3. **The Z-score separation hypothesis only partly holds**: Walker 12k clearly has a
   heavier tail than 200k (z>1.5: 4.8% vs 0.65%), but **Hopper does not** (0.17% vs
   0.44%); the shared-batch 5-member ensemble has `ens_std ≈ 1.1` at both steps.
   This triggers the pre-registered stop rule to inspect ensemble diversity before
   breadth.

Per protocol, **do not run Phase 3B-2 breadth / Holdout Gate 3 yet**.

## M1-1: 5-member FQE ensemble

24 models (12k/200k ×2 tasks ×6 seeds), 100k steps each; fresh 5-member ensembles
initialised independently, shared-batch training, mean target. All 24 trained in
~17 min on CPU with 24 concurrent jobs.

Standard Z-score distribution (RATS β=0.5):

| Step / task | z mean | z>1.0 | z>1.5 | ens_std |
|---|---:|---:|---:|---:|
| 200k Walker | 0.295 | 2.8% | 0.65% | 1.09 (seed 84) |
| 12k Walker | 0.479 | 10.3% | 4.83% | 1.16 (seed 84) |
| 200k Hopper | 0.266 | 2.4% | 0.44% | 0.45 (seed 84) |
| 12k Hopper | 0.237 | 1.26% | 0.17% | 0.42 (seed 84) |

- Walker separation is clear; Hopper is not. The ensemble uncertainty is almost
  identical across 12k/200k (`ens_std` 1.09 vs 1.16 Walker; 0.45 vs 0.42 Hopper),
  suggesting the shared-batch ensemble is not capturing enough epistemic diversity;
  an independent-bootstrap / randomized-prior ensemble is the next thing to try
  (not yet run).
- Override rates at β=0.5: 200k standard 20.9%/17.9%, 12k standard 35.6%/15.7%
  (Walker/Hopper); β=2 drops to 0.3–0.4%.

## M1-2: RATS core (β sweep, cooldown 5, no cap2, mixed TR+DDPM pool)

Δ vs B; [95% paired bootstrap CI]. B = 3216.9 Hopper / 6044.6 Walker for 200k.

| Protocol | β | Hopper Δ | Walker Δ | Hopper override | Walker override |
|---|---:|---:|---:|---:|---:|
| 200k standard | 0.5 | **+68.0 [−62.5, 244.9]** | +1.1 [−44.6, 56.1] | 17.9% | 20.9% |
| 200k standard | 1.0 | +24.2 [−43.1, 123.1] | −2.3 [−33.7, 35.0] | 3.9% | 3.7% |
| 200k standard | 1.5 | −0.7 [−44.5, 55.3] | −3.9 [−17.6, 5.3] | 1.0% | 0.9% |
| 200k standard | 2.0 | −4.8 [−35.8, 26.5] | −0.5 [−5.5, 4.2] | 0.4% | 0.3% |
| 200k dense5 | 0.5 | −68.7 [−214.9, 115.2] | +30.7 [−13.6, 122.6] | 33.5% | 12.7% |
| 200k dense5 | 1.0 | −26.1 [−131.2, 61.7] | +10.5 [−33.8, 73.5] | 12.7% | 2.6% |
| 200k dense5 | 2.0 | −16.7 [−67.9, 22.2] | +5.9 [−31.0, 53.0] | 2.8% | 0.3% |
| **200k dense1** | **0.5** | **−408.4 [−637.8, −207.6]** | +46.1 [−1.8, 132.5] | 21.5% | 9.8% |
| 200k dense1 | 1.0 | −348.9 [−638.3, −108.6] | +11.9 [−51.8, 100.5] | 7.6% | 2.1% |
| 200k dense1 | 1.5 | −186.4 [−488.9, 19.4] | +30.5 [−11.1, 117.4] | 3.5% | 0.7% |
| 200k dense1 | 2.0 | −102.8 [−293.4, 24.1] | +27.3 [−9.0, 107.8] | 1.8% | 0.3% |
| 12k standard | 0.5 | **+121.1 [−21.0, 244.6]** | **+70.7 [−186.3, 332.3]** | 15.7% | 35.6% |
| 12k standard | 1.0 | **+64.2 [0.4, 164.6]** | +11.1 [−204.4, 218.1] | 2.4% | 13.2% |
| 12k standard | 1.5 | +12.0 [−0.2, 49.3] | −35.8 [−228.1, 144.9] | 0.1% | 6.9% |
| 12k standard | 2.0 | 0.0 [0,0] | −31.7 [−213.5, 108.5] | 0% | 3.4% |

- β=0.5 is the only point with large 12k gains and positive 200k standard, but it
  collapses Hopper dense1. Raising β removes the collapse gradually but also removes
  the gains; **no single β passes both**.
- Cooldown c=5 helps avoid consecutive overrides but does not stop the 12k gain at
  β=0.5 nor dense1 collapse; at dense1 β=0.5 Hopper there are ~388 cooldown skips
  but still ~215 overrides.

## M1-3: proposal alignment — TR-only vs DDPM-only

Δ vs B at β=0.5 (other β in `rats_summary.json`); B same as above.

| Protocol | Pool | Hopper Δ | Walker Δ | Hopper override | Walker override |
|---|---|---:|---:|---:|---:|
| 200k standard | **TR** | **+72.2 [−49.6, 245.2]** | +1.9 [−21.1, 31.5] | 7.6% | 11.6% |
| 200k standard | DDPM | +3.2 [−94.5, 121.0] | −1.2 [−36.5, 43.6] | 14.5% | 11.4% |
| 200k dense5 | **TR** | **+55.5 [−72.3, 227.2]** | +17.3 [−37.7, 98.0] | 13.2% | 8.4% |
| 200k dense5 | DDPM | −135.2 [−254.2, −21.9] | +17.7 [−27.4, 104.5] | 29.6% | 7.4% |
| 200k dense1 | **TR** | **+9.9 [−123.0, 170.9]** | **+40.7 [0.5, 123.2]** | 9.2% | 6.4% |
| 200k dense1 | DDPM | −426.0 [−632.7, −225.5] | +29.8 [−9.9, 111.8] | 19.4% | 5.7% |
| 12k standard | TR | +11.5 [−1.4, 30.3] | +32.9 [−179.2, 253.8] | 1.7% | 21.9% |
| 12k standard | DDPM | +119.8 [−23.4, 242.9] | +77.4 [−251.6, 402.6] | 14.5% | 26.3% |

- **Local TR is the safe proposal**: 200k dense1 Hopper goes from −426.0 (DDPM) to
  +9.9 (TR), dense5 −135.2 → +55.5, standard +3.2 → +72.2. Walker dense1 TR +40.7
  with CI excluding zero. Selected distances drop from old DDPM 0.31–0.95 to
  ~0.10 for mixed/RATS and ~0.05–0.15 for TR.
- **DDPM is the source of the weak-policy gain** (12k Hopper +119.8, Walker +77.4),
  but also of the strong-policy dense1 collapse. A fixed mix inherits the collapse.
- TR-only has weak-policy gains much below the Stage 1 target (+11.5 vs +90 Hopper).
  The tradeoff is not solved by β alone.

### Additional zero-retrain control: projected DDPM directions (radius 0.30)

We also projected every DDPM candidate toward `a_B` to radius 0.30 (`proj` pool:
anchor + local Gaussian + projected DDPM; no retraining):

| Protocol | β | Hopper Δ | Walker Δ |
|---|---:|---:|---:|
| 12k standard | 0.5 | +12.3 [−29.9, 46.0] | −64.0 [−315.8, 178.4] |
| 200k standard | 0.5 | +74.2 [−40.0, 245.3] | +10.4 [−26.2, 61.8] |
| 200k dense5 | 0.5 | +23.9 [−103.0, 180.2] | +25.2 [−23.8, 115.4] |
| 200k dense1 | 0.5 | −46.2 [−153.2, 49.7] | +46.5 [3.7, 132.2] |

Projection removes the dense1 catastrophe (−46 vs −408 for unprojected mix), but
**does not recover the 12k gain** (Hopper +12.3, Walker −64.0). The weak-policy gain
comes from DDPM directions that are far outside the local trust region; merely
reducing their radius is not enough. This strengthens the case for AWR-DDPM or an
adaptive headroom/proposal authority rather than a fixed local projection.

## Decision and next steps

- **Stage 1 RATS core is not passed**: mixed RATS fails dense1 safety; TR-only passes
  200k safety but fails 12k gain target; Z separation is only clear on Walker.
- Do **not** start Phase 3B-2 breadth or Holdout Gate 3 yet.
- Next diagnostics/repair options (in order):
  1. **Ensemble diversity**: retrain 5-member FQE with independent bootstrap streams
     (or randomized prior functions) and re-check Hopper z separation / `ens_std`;
     shared-batch ensemble appears under-dispersed.
  2. **Adaptive proposal authority**: TR always; allow global DDPM only when a
     strict headroom signal (e.g. high z on multiple candidates, ensemble spread,
     or advantage-weighted AWR-DDPM) says the weak policy needs it. Do not simply
     lower β globally.
  3. **AWR-DDPM**: implement advantage-weighted proposal; test whether it supplies
     the 12k gain at lower OOD distance without dense1 collapse.
  4. Retry Minari medium-replay / HalfCheetah data preparation (HuggingFace download
     timed out; use a mirror or pre-download) only after Stage 1 is passed.

## Files

```text
STAGE130_RATS_STAGE1_RESULTS.md
STAGE130_RATS_STAGE1_PROTOCOL.md
docs/results/stage130_rats_stage1/*.json  (13 conditions, each with 6 models)
runs/stage130_rats/...
checkpoints/stage130_ens_{12k,200k}/fqe_*.pt  (24 × 5-member ensembles)
scripts/stage130/{train_fqe_ensemble.py,rats_eval.py,rats_summarize.py,rats.sbatch}
```
