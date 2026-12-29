# Stage 13.2 Gate 4B — Family B HR-Search dense1 (5-cell Holdout 96–107)

2026-12-29 · HR-Search: `h_data==0 → F_H0`, `h_data>0 → TR16` (frozen in
[STAGE132_GATE4B_PROTOCOL.md](STAGE132_GATE4B_PROTOCOL.md)) · 12 unseen seeds ×
64 starts per cell · paired bootstrap 20,000 · Holm-Bonferroni over the
pre-registered 5-test Family B.

## Family B results (HR-Search − B)

| Cell | B | HR-Search | Δ [95% CI] | p_boot | Holm p | Holm sig | wins | safety |
|---|---:|---:|---:|---:|---:|---|---:|---|
| **HalfCheetah IQL 200k** | 5042.5 | 6071.0 | **+1028.5 [972.5, 1074.0]** | 5e−05 | 0.00025 | **yes** | **12/12** | pass |
| Hopper TD3+BC 200k | 2830.1 | 3002.7 | +172.6 [10.7, 339.6] | .0354 | .1416 | no | 9/12 | pass |
| Hopper IQL 200k | 2837.5 | 2980.0 | +142.5 [−24.4, 325.7] | .0969 | .2172 | no | 8/12 | pass |
| Walker IQL 200k | 6039.7 | 6065.3 | +25.7 [−2.4, 60.2] | .0724 | .2172 | no | 9/12 | pass |
| Walker TD3+BC 200k | 6026.5 | 6029.4 | +2.8 [−50.9, 71.4] | .9885 | .9885 | no | 5/12 | pass |

Safety criterion (pre-registered): for termination cells, CI lower > −100 and
worst model mean drop > −500. All five cells pass safety; worst model deltas:
HC +879.3, Hopper TD3 −353.8, Hopper IQL −309.4, Walker IQL −16.8, Walker TD3 −68.4.

## Reading

- **HalfCheetah** is a strong positive Holdout result: F_H0 +1028.5, 12/12 seeds,
  CI far above 0, after Holm.
- **Hopper TD3+BC** is positive raw/CI (p=.035), but **not Holm-significant**
  after the 5-test correction (Holm p=.142). Do not report it as a confirmatory
  win in the family-wise table.
- Hopper/Walker IQL are positive point estimates with CIs crossing 0; Walker TD3
  is neutral. All termination cells satisfy the pre-registered safety bound, but
  no termination cell has a Holm-significant positive gain.
- **Gate 4B status**: Family B is complete and passes safety; only HC is a
  significant positive. Family A (5-cell short-window causal matrix) and
  TD3/HC unconstrained Holdout baselines are **not yet run**, so Gate 4B is not
  fully complete and cannot be described as a full confirmatory pass.

## Files

```text
STAGE132_GATE4B_HR_RESULTS.md
docs/results/stage132_gate4b_hr/{endpoints.csv,integrity.csv,*.json}
checkpoints/stage132_holdout_hc/{iql_,world_done_,diff_}*.pt
checkpoints/stage132_holdout_hc_ens/fqe_*.pt
runs/stage132_gate4b/{hc_iql_f_h0_dense1,td3_*_tr16_dense1,iql_*_tr16_dense1}/...
```
