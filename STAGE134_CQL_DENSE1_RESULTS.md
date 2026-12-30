# Stage 13.4 CQL α=0.1 — dense1 full-episode tradeoff (dev 84–89)

2026-12-30 · CQL α=0.1 FQE ensembles trained on same dev actors; evaluation is
zero-retraining dense1 F_H0 (32 DDPM, argmax mean FQE, no gate) · 6 seeds ×64
starts · paired bootstrap 20,000. This tests whether the Hopper short-window
safety fix survives a full episode / dense1.

## Results (Δ vs B)

| Cell | B | plain F_H0 | CQL α=0.1 F_H0 |
|---|---:|---:|---:|
| HalfCheetah dev | 5057.9 | **+937.5 [838.7,1027.9]** | **−2307.7 [−2631.7,−1985.9]**, 0/6 |
| Hopper dev | 3216.9 | **−2930.9 [−3297.5,−2505.9]**, 0/6 | **−1599.6 [−1880.2,−1286.2]**, 0/6 |

(plain HC value is the Stage 13.1 dev result; HC CQL F_H0 uses the same dev
84–89 actors/FQE protocol.)

## Reading

- **CQL destroys the HalfCheetah dense1 positive scaling**: plain F_H0 +937.5 →
  CQL F_H0 −2307.7. Conservative training strongly suppresses the no-termination
  return advantage.
- **Hopper dense1 still collapses under CQL**: −2930.9 → −1599.6 (a ~1331-point
  improvement) but F_H0 remains catastrophically negative, 0/6. The CQL
  short-window F16 safety fix does **not** translate into safe full-episode dense1.
- Combined with the short-window results (Hopper fixed; Walker partial; HC
  −39.6), CQL α=0.1 is a **strong short-window Hopper safety diagnostic but not a
  universal safe search solution**, and it has a severe HC benefit cost.
- Do not claim CQL solves test-time search. If pursuing CCF-A, one would need a
  hazard-aware/tradeoff-aware conservative design and a full HC/Walker dense1
  tradeoff frontier.

## Files

```text
STAGE134_CQL_DENSE1_RESULTS.md
docs/results/stage134_cql_dense1/{hc_dev_cql_fh0,hopper_dev_cql_fh0,hopper_dev_plain_fh0}.json
runs/stage134_cql_dense1/...
```
