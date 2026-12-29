# Stage 13.3 Step 1.1 — pessimism / soft scoring + R16 on 5-cell Holdout

2026-12-29 · pre-registered in [STAGE133_SCORER_PROTOCOL.md](STAGE133_SCORER_PROTOCOL.md)
(hashes committed at `79d7fb9`) · 5 cells ×12 seeds ×64 starts ×8 arms (7 for TD3)
· 120 shards · 33 primary tests (Holm-Bonferroni α=.05).

## Primary results (Δ vs B; paired bootstrap 20,000)

| Cell | F16_mean | F16_minQ | F16_lcb2 | A16_lcb2 | F16_soft | R16 | F16_iqlQ |
|---|---:|---:|---:|---:|---:|---:|---:|
| HalfCheetah IQL | +12.1 ns | +4.0 ns | +11.4 ns | +13.0 ns | −10.2 ns | **−99.5** | **−135.1** |
| Hopper IQL | **−719.5** | **−373.3** | −236.0 ns | −227.9 ns | **−406.3** | +23.2 ns | **−473.2** |
| Hopper TD3+BC | **−720.8** | −352.2 ns | −257.5 ns | −261.1 ns | **−490.5** | +70.9 ns | — |
| Walker IQL | **−1157.0** | **−657.7** | **−364.6** | **−431.1** | **−720.7** | **−822.4** | **−2489.9** |
| Walker TD3+BC | **−1107.2** | **−665.1** | **−454.8** | **−532.6** | **−691.1** | **−803.5** | — |

Bold = Holm-significant (33-test family). Full CIs/p/Holm in
`docs/results/stage133_scorer/endpoints.csv`.

## Descriptive contrasts vs F16_mean

| Cell | minQ−mean | lcb2−mean | A16_lcb2−mean | soft−mean | R16−mean |
|---|---:|---:|---:|---:|---:|
| Hopper IQL | +346.2 | +483.5 | +491.6 | +313.2 | +742.7 |
| Hopper TD3+BC | +368.6 | +463.3 | +459.6 | +230.3 | +791.7 |
| Walker IQL | +499.3 | +792.4 | +725.9 | +436.3 | +334.6 |
| Walker TD3+BC | +442.2 | +652.4 | +574.6 | +416.1 | +303.7 |
| HalfCheetah IQL | −8.1 | −0.7 | +0.9 | −22.3 | −111.6 |

## Reading

- **Pessimistic/soft scoring substantially reduces the collapse in Hopper**
  (`lcb2`/`A16_lcb2` −228/−236 vs F16_mean −720), but it does **not eliminate**
  it: Hopper lcb2/A16_lcb2 remain negative point estimates with raw 95% CIs below
  0 (though not Holm-significant after 33 tests); minQ/soft remain Holm-significant
  negative.
- **Walker remains catastrophic for every scorer**: minQ −658/−665, lcb2
  −365/−455, A16_lcb2 −431/−533, soft −721/−691, all Holm-significant below B.
  IQL twin-Q is even worse on Walker IQL (−2490), and on Hopper IQL (−473).
- **HalfCheetah**: all FQE-based scorers (mean/minQ/lcb2/A16_lcb2/soft) are ≈0/ns
  and preserve B-level return in this short window; **IQL twin-Q (−135) and R16
  (−99.5)** are significantly worse. Replacing FQE with IQL Q is not safe on HC.
- **R16** is harmless on Hopper (+23/+71 ns) but strongly harmful on Walker
  (−822/−803): random large DDPM steps themselves destabilize Walker; Hopper's
  F16 collapse is mainly active selection.
- Therefore: **the collapse is not merely an artifact of naive mean-Q argmax**.
  Standard min-Q / LCB / softmax and IQL twin-Q still fail on Walker; the strongest
  mitigation is reducing selection pressure plus local/structural constraints.
  This strengthens the mechanistic conclusion and weakens the idea that a single
  pessimistic scorer can replace K/locality/spacing controls.

## Files

```text
STAGE133_SCORER_PROTOCOL.md
STAGE133_SCORER_RESULTS.md
docs/results/stage133_scorer/{endpoints,contrasts,integrity}.csv
runs/stage133_scorer/{raw,summary,driver.log}
```
