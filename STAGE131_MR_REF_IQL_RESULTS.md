# Stage 13.1 — Reference-IQL extraction diagnostic on Hopper MR (seed 84)

2026-12-28 · single-seed diagnostic; extends [STAGE131_MR_2X2_RESULTS.md](STAGE131_MR_2X2_RESULTS.md)
· B = direct actor, 64 standard starts.

## Implementation change

The project IQL actor used standardized advantages, `clamp(max=20)`, and an extra
unweighted BC loss `+ mse.mean()`. A reference-aligned extraction variant uses:

- raw advantage `q_min - v`;
- `exp(beta * adv)`, clamp at 100;
- weighted MSE only, no extra unweighted BC term.

Everything else (V/Q expectile, tau=0.7, beta=3.0, data, 200k steps, seed84) is
unchanged.

## Result (Hopper seed 84, 200k IQL, beta=3.0)

| Extraction | Data split | B return | mean length |
|---|---|---:|---:|
| project actor (std adv, clamp20, +BC) | old 402-episode split | 1186.5 | 360.5 |
| project actor | fixed 2041-episode shuffled split | 1050.6 | 323.2 |
| **reference actor (raw adv, clamp100, no extra BC)** | old split | **2031.6** | 623.4 |
| **reference actor** | fixed split | **1589.9** | 482.1 |

- Reference extraction improves B by **+845.1** on old split and **+539.3** on fixed
  split. This is the largest single factor found so far.
- With reference extraction, **old split > fixed split** by +441.7 on this seed.
  The split fix alone remains unsupported as a B improvement; the split bug is
  real (2041 vs 402 episodes) but not the dominant cause of low B.
- Even reference old-split B=2031.6 is still below literature Hopper MR ~2500–3000;
  residual factors may include reward normalization / exact IQL trainer details.
- Single seed; no significance claim; MR results still cannot be treated as
  confirmed until multi-seed.

## Interpretation

The main MR baseline problem appears to be **policy extraction / BC implementation**
(standardized advantage, clamp 20, extra BC), not just the data split or beta.
`beta=3.0` helps, but only with reference-like extraction does B reach ~2032.
All prior MR RATSB2 claims based on the weak project IQL actor remain provisional.

## Files

```text
STAGE131_MR_REF_IQL_RESULTS.md
docs/results/stage131_mr2x2/eval_{old,fixed}_beta3_ref.json
checkpoints/stage131_mr2x2/iql_hopper_s84_*_beta3_ref.pt
models/stage76/iql.py (--ref-actor; default behavior unchanged)
```
