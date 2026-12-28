# Stage 13.2 Phase A3 — counterfactual `terminate_when_unhealthy=False`

2026-12-28 · dev Hopper/Walker IQL 200k seeds 84–89 · 6 seeds ×64 starts · same
arms as A1 · exploratory, not a pre-registered confirmatory endpoint.

## Result

**Removing the termination rule has very different effects on Hopper vs Walker.**

| Task | F16−F1 | A16−B | G4_true4−F16 | L16−G4 | Burst−F16s5 |
|---|---:|---:|---:|---:|---:|
| Hopper no-terminate | −333.2 [−765.7,−10.3] raw p=.041, Holm .204 | −298.9 [−697.0,11.1] ns | +311.7 [−9.6,744.4] raw p=.060, Holm .241 | −5.0 ns | +193.5 ns |
| Walker no-terminate | **−687.4 [−1065.8,−356.3]** Holm sig | **−645.4 [−1031.1,−332.3]** Holm sig | **+504.2 [177.9,867.0]** Holm sig | +167.5 raw .017, Holm .100 | **−488.8 [−798.9,−220.7]** Holm sig |

Arm means (all episodes length 1000 under no-termination):

| Arm | Hopper | Walker | Hopper unhealth | Walker unhealth |
|---|---:|---:|---:|---:|
| B | 3229.7 | 6055.7 | 112.0 | 4.3 |
| F1 | 3241.3 | 6066.2 | 107.8 | 4.3 |
| F16 | 2908.1 | 5378.8 | 200.2 | 91.0 |
| A16 | 2930.8 | 5410.2 | 194.2 | 83.5 |
| F16s5 | 3015.0 | 6031.4 | 167.8 | 6.2 |
| G4_true4 | 3219.8 | 5883.0 | 114.3 | 24.6 |
| L16 | 3214.8 | 6050.5 | 116.6 | 4.2 |
| Burst | 3208.5 | 5542.6 | 115.5 | 69.5 |

## Interpretation

- **Hopper**: removal of termination strongly attenuates the causal collapse and
  makes most tests non-significant. F16 still loses −321.6 in point estimate and
  unhealthy counts double (112→200), but the large effects are largely
  termination-amplified. G4_true4 restores B-level return with ~114 unhealthy steps.
- **Walker**: exposure/anchor/selection-pressure/spacing effects survive removal of
  termination (all Holm-significant), with real physical unhealth (B 4.3 → F16 91
  unhealthy steps). Walker collapse has a substantial physical-instability component
  independent of the termination cutoff.
- Recovery from unhealthy is rare in both tasks (recovered_rate low; a few % at
  most), consistent with loss of stability.
- This resolves the cross-task confound: termination is a major amplifier for
  Hopper, but Walker includes a large non-termination physical failure channel.
- Exploratory only; `dose_counterfactual.py` is a separate copy, not part of the
  pre-registered A1 code hash. No new holdout.

## Files

```text
STAGE132_A3_RESULTS.md
docs/results/stage132_a3/{arms,endpoints,trace,integrity,descriptive_paired}.csv
runs/stage132_a3/counterfactual/raw/...
```
