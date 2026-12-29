# Stage 13.2 Gate 4B — Family A 5-cell causal short-window Holdout (96–107)

2026-12-29 · 5 cells ×12 unseen seeds ×64 starts = 3,840 episodes per arm family ·
8 arms (B, F1, F16, A16, F16s5, G4_true4, L16, Burst) · 25 pre-registered
endpoint tests (5 cells ×5), paired bootstrap 20,000, Holm-Bonferroni α=.05 ·
protocol [STAGE132_GATE4B_PROTOCOL.md](STAGE132_GATE4B_PROTOCOL.md)

## Result summary

**16/25 endpoints pass Holm.** Pattern is highly consistent with termination risk:

| Cell | F16−F1 | A16−B | G4−F16 | L16−G4 | Burst−F16s5 |
|---|---:|---:|---:|---:|---:|
| HalfCheetah IQL | −0.2 ns | +8.4 ns | −18.0 ns | +24.2 ns (Holm .261) | −5.7 ns |
| Hopper IQL | **−770.3** | **−721.4** | **+625.1** | +145.6 ns | −86.3 ns |
| Walker IQL | **−1135.8** | **−1175.4** | **+803.2** | **+284.6** | **−689.9** |
| Hopper TD3+BC | **−756.4** | **−708.4** | **+668.3** | +123.7 ns | −185.2 ns |
| Walker TD3+BC | **−1073.2** | **−1258.6** | **+700.5** | **+311.9** | **−664.4** |

Bold = Holm-significant. Exact CIs/Holm p in `docs/results/stage132_gate4b_family_a/endpoints.csv`.

Key patterns:

- **HalfCheetah (no termination)**: all causal effects ≈0/ns — no harm, no
  selection-pressure collapse; matches its positive dense1 F_H0 scaling.
- **Hopper (both algorithms)**: exposure, naive-anchor, and selection-pressure
  effects significant; locality and spacing not Holm-significant.
- **Walker (both algorithms)**: all five effects Holm-significant, including
  locality +285/+312 and spacing −690/−664.
- Cross-algorithm replication is strong for the core exposure/anchor/selection
  effects (Hopper/Walker IQL and TD3).

## Latency

`G4_true4` truly samples 4 (not top-4 of 32); measured ~3.9–4.0 ms/call vs
~5.9–6.0 ms for 32-sample arms (~1.5× faster), not 8×. Report honestly.

## Gate 4B status

- **Family A primary matrix: complete** (25 tests; 16 Holm-significant).
- **Family B primary matrix: complete**; HC IQL 200k HR-Search is
  Holm-significant (+1028.5, 12/12); termination cells safe but not Holm-positive
  (see `STAGE132_GATE4B_HR_RESULTS.md`).
- Remaining descriptive/auxiliary gaps: TD3/HC unconstrained dense1 baselines on
  Holdout, TD3/HC 12k arms, some trace/latency analyses. These do not change the
  pre-registered Family A/B primary outcomes but should be disclosed.
- The 200k IQL HR-Search results are in the Family B report: Hopper +142.5 ns;
  Walker +25.7 ns.

## Files

```text
STAGE132_GATE4B_FAMILY_A_RESULTS.md
docs/results/stage132_gate4b_family_a/{endpoints,arms,trace,integrity,descriptive_paired}.csv
runs/stage132_gate4b/family_a/{raw,summary}/...
```
