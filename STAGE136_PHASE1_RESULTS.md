# Stage 13.6 Phase 1 — calibrated CQL × structural controls and IDQL/SfBC dense1

2026-12-31 · branch `stage13.6-ccfa` · zero retraining · dev 84–89 (Phase 1A)
and Holdout 96–107 (Phase 1B) · paired two-level bootstrap 20,000 ·
all episodes full-horizon dense1 unless noted.

## 1. Phase 1A — CQL margin 0.01 × structure on dev 84–89

![CQL x structure dense1 complementarity](docs/results/stage136_cql_complementarity/cql_structure_dense1.png)

Data: 3 tasks ×6 seeds ×64 starts; CQL FQE
`checkpoints/stage135_cql/margin_a0.01`; plain FQE existing.  T R16/RATSB2
use the existing RATS logic; the other six arms are controlled DDPM/LCB
variants from `STAGE136_PROTOCOL.md` §1.  Complete CSV:
`docs/results/stage136_cql_complementarity/cql_complementarity.csv`.

### CQL `margin 0.01`: Δ vs B, dense1 F_H0-style arms

| task | B | F_H0 | G4_H0 | L_H0 | F_H0_s5 | A_H0_lcb2 | L_H0_lcb2 | TR16 | RATSB2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hopper | 3216.9 | −1657.7 | −1514.7 | +103.4 | **+203.4** | −1288.8 | **+237.1** | +163.4 | +184.1 |
| Walker | 6044.6 | −4728.3 | −3951.2 | −364.3 | **−14.1** | −3627.0 | **−44.1** | +26.7 | +26.5 |
| HalfCheetah | 5057.9 | +1131.8 | −159.5 | +579.6 | **+346.9** | +951.7 | **+529.5** | +151.1 | +112.7 |

Worst single-seed mean Δ vs B (Hopper/Walker): `F_H0_s5` −188.1 / −186.2;
`L_H0_lcb2` −139.8 / −160.2; `TR16` −3.0 / −15.0; `RATSB2` −20.5 / −31.4;
`L_H0` −521.8 / −602.5; `G4_H0` −2095.2 / −4311.3; `A_H0_lcb2` −1978.1 /
−4217.1.  Full per-seed table:
`docs/results/stage136_cql_complementarity/per_seed.csv`.

### What CQL adds over plain structure

| task | arm | plain Δ vs B | CQL Δ vs B | CQL−plain [95% CI] |
| :--- | :--- | ---: | ---: | :--- |
| Hopper | F_H0_s5 | −1819.2 | **+203.4** | **+2022.5 [1876.3,2137.8]**, 6/6 |
| Hopper | L_H0_lcb2 | −674.1 | **+237.1** | **+911.2 [557.1,1288.7]**, 6/6 |
| Walker | F_H0_s5 | −93.3 | −14.1 | +79.2 [−20.2,189.8], 5/6 |
| Walker | L_H0_lcb2 | −88.3 | −44.1 | +44.2 [−46.2,140.9], 5/6 |
| HalfCheetah | F_H0_s5 | +323.4 | +346.9 | +23.4 [−28.2,95.6], 3/6 |
| HalfCheetah | L_H0_lcb2 | +544.0 | +529.5 | −14.5 [−42.4,20.3], 1/6 |

- **CQL alone does not solve dense1**: CQL+F_H0 is still −1657.7 / −4728.3 on
  Hopper/Walker.  CQL+G4, CQL+L_H0 and CQL+A_H0_lcb2 are also unsafe.
- **Calibrated CQL + light structure works on dev**: `F_H0_s5` (cooling) and
  `L_H0_lcb2` (nearest-4 + symmetric LCB) both clear the pre-registered
  Hopper/Walker safety criterion; active gating TR16/RATSB2 also clears it.
- **The CQL gain is task-specific**: on Hopper the two light structures move
  from catastrophic (−1819 / −674) to safe (+203 / +237); on Walker they are
  near-neutral and CQL adds little; on HalfCheetah CQL−plain is n.s./negative
  because plain structure already gives the gain.  It is not a universal
  "+SOTA" effect.
- **Selection (rule fixed before reading)**: `mode = A_safe_complementarity`;
  selected **`CQL + L_H0_lcb2`** and **`CQL + F_H0_s5`** (highest HC Δ among
  safe-eligible arms).  `L_H0`, `G4_H0`, `A_H0_lcb2` failed safety.
  `selection.json` records the rule and evidence.

## 2. Phase 1B — IDQL / SfBC full-episode dense1 on Holdout 96–107

Full IQL checkpoints loaded (q1, q2, v, actor); 3 cells ×12 seeds ×64 starts;
no retraining; every step from start through episode end.  CSV:
`docs/results/stage136_idql_dense1/idql_sfbc_dense1.csv`.

Δ vs B [95% CI], model wins (out of 12 seeds):

| task | B | IDQL exp70 N32 | IDQL exp90 N32 | IDQL greedy N32 | SfBC β=.5 | SfBC β=2 | SfBC β=5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hopper | 2837.5 | −2245.9 [−2615.7,−1864.4], 0 | −2174.8 [−2554.6,−1782.5], 0 | −2492.1 [−2861.0,−2109.6], 0 | −2137.7 [−2486.2,−1777.6], 0 | −2413.5 [−2775.2,−2044.6], 0 | −2520.0 [−2884.1,−2148.6], 0 |
| Walker | 6039.7 | −5686.3 [−5737.1,−5627.4], 0 | −5546.7 [−5606.0,−5482.8], 0 | −5667.8 [−5740.9,−5587.0], 0 | −5576.0 [−5635.6,−5509.6], 0 | −5331.8 [−5460.1,−5189.5], 0 | −5559.2 [−5690.2,−5421.8], 0 |
| HalfCheetah | 5042.5 | −4269.6 [−4350.2,−4186.7], 0 | −3668.5 [−3813.5,−3511.9], 0 | −280.5 [−560.7,−29.1], 3 | −3187.0 [−3312.1,−3068.7], 0 | +1.7 [−86.3,74.0], 6 | **+749.7 [681.0,805.7], 12** |

- On Hopper and Walker **every** IDQL/SfBC arm collapses by 2,100–5,700 points
  with 0/12 winning seeds.  The short-window-safe IDQL expectile arms do not
  survive full-episode exposure.
- On HalfCheetah only `SfBC β=5.0` is strongly positive and wins 12/12;
  β=2 is neutral; β=.5 and both IDQL expectiles are strongly negative, and
  greedy N32 is mildly negative.  Thus no single temperature/expectile
  provides both termination-task safety and non-termination gain; high β
  gains on HC while collapsing on Hopper/Walker.
- This closes the reviewer gap that IDQL/SfBC had only been tested in a
  16-step window.  It is descriptive (no Holm family here).

## 3. Decision carried into Phase 2

Phase 2 Holdout protocol (`STAGE136_MUJOCO_CQL_HOLDOUT_PROTOCOL.md`, commit
`08c3ea4`) locks `CQL+L_H0_lcb2` and `CQL+F_H0_s5`, all 3 tasks ×12 seeds,
the 18-test Holm family, and the safety criteria.  No Holdout arm switching.

## 4. Artifacts

```text
STAGE136_PHASE1_RESULTS.md
STAGE136_PROTOCOL.md
docs/results/stage136_cql_complementarity/{cql_complementarity,per_seed}.csv
docs/results/stage136_cql_complementarity/selection.json
docs/results/stage136_idql_dense1/{idql_sfbc_dense1,per_seed}.csv
runs/stage136_cql_complementarity/...
runs/stage136_idql_sfbc_dense1/...
scripts/stage130/stage136_cql_complementarity.py
scripts/stage130/stage136_idql_sfbc_dense1.py
```
