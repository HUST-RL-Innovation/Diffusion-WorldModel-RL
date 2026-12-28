# Stage 13.2 Phase B1 — true-frozen RPF / independent-batch gate

2026-12-28 · Hopper dev 84–89 · 12k and 200k IQL actors · 100k FQE · 5 members ·
per-member independent mini-batches · per-node ≤4 tasks.

## What was fixed

The previous RPF run did not freeze `priors`. This run:

- freezes `priors` (`requires_grad_(False)`), excludes them from the optimizer, and
  wraps prior evaluation in `no_grad`;
- EMA updates only `nets` (not priors);
- each member samples its own mini-batch (`--independent-batch`);
- groups:
  1. `IndepTarget + IndepBatch` (no prior);
  2. `TrueFrozenRPF`: same + frozen RPF, `prior_scale=0.1`.

## Results

| Group | 12k standard Δ vs B | 12k Z mean / z>1.5 | 200k standard Δ | 200k Z mean / z>1.5 | 200k dense1 unlimited Δ [CI] |
|---|---:|---:|---:|---:|---:|
| IndepTarget+IndepBatch | +35.4 [−8.4, 98.0] | 0.086 / 0.00% | −16.2 [−64.3, 5.2] | 0.106 / 0.00% | **−406.2 [−756.7, −92.8]** |
| TrueFrozenRPF (prior .1) | +29.5 [−1.9, 80.6] | 0.100 / 0.02% | −1.1 [−20.0, 17.8] | 0.118 / 0.00% | **−70.2 [−280.8, 139.8]** |

`ens_std` at 100k: Indep 12k ~2.06–3.42, 200k 1.17–1.32; RPF 12k ~1.60–3.18,
200k 1.27–1.29. Freezing + prior 0.1 did not bring uncertainty into the hoped
0.6–1.2 range and did **not** produce 12k/200k Z separation.

## Gate decision

**KILL** both groups by the pre-registered B1 gate:

- GO requires 12k/200k Z separation **and** 200k dense1 without B_d=2 safe
  (Δ ≥ −30). Neither group meets the Z criterion; Indep dense1 −406.2; frozen-RPF
  dense1 −70.2 (still below −30, 1/6 wins).
- Therefore **close the RPF line** for the main paper; report it as a negative
  uncertainty-calibration diagnostic. RPF prior 0.1 reduces dense1 harm vs
  independent-batch alone, but does not make unrestricted search safe.
- This also means the previous `STAGE131_RPF_RESULTS.md` statement "RPF fails" was
  not a clean RPF test (priors unfrozen, prior scale 1.0); this frozen re-test is
  the valid negative result. Both old and new runs are archived.

## Files

```text
STAGE132_B1_RESULTS.md
docs/results/stage132_b1_eval/*.json
checkpoints/stage132_b1_{indep,rpf}/...
runs/stage132_b1_eval/...
```
