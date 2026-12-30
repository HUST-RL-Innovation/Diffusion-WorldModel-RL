# Stage 13.4 Phase 2 (Route B) — final report

2026-12-30 · branch `stage13.4-phase2` · pre-registration
`STAGE134_PHASE2_PROTOCOL.md` (commit `3d1a760`), errata
`STAGE134_PHASE2_PROTOCOL_ERRATA.md`.

## Executive summary

Phase 2 tested a CQL-conservative FQE critic (Step 2.1) and a D4RL AntMaze
base-policy gate (Step 2.2).

- **CQL α=0.1 removes the Hopper short-window F16_mean collapse** on dev
  (6 seeds) and unseen Holdout actors (12 seeds): Holdout plain F16_mean
  −719.5 → CQL +50.4; paired CQL−plain **+769.9 [431.7,1174.1]**, 12/12.
  This is the clearest positive Phase 2 result, but the comparison was
  exploratory (no pre-registered multiple-comparison family for Step 2.1).
- **CQL is not a universal solution.** It only partially mitigates Walker,
  costs short-window HalfCheetah return, destroys HalfCheetah's dense1 positive
  scaling (+937.5 → −2307.7), and does not rescue Hopper dense1
  (plain −2930.9 → CQL −1599.6, still 0/6). The conservative-vs-return
  tradeoff is severe.
- **AntMaze gate fails** under a validated D4RL-compatible adapter: IQL
  (1M, seed 134) reaches 40/64 = 62.5% on umaze (threshold 75%) and 0/64 on
  medium-diverse (threshold 55%). Per protocol we did not proceed to AntMaze
  search. The earlier 0%/0% v4 evaluation was invalid and is archived.
- Phase 2 is **not** a CCF-A-ready method result. The honest contribution is a
  concrete Hopper short-window safety mechanism plus a documented negative
  tradeoff and a failed AntMaze base-policy gate.

## Step 2.1 — CQL α=0.1

### Protocol and alpha selection

- Added standard CQL penalty to the 5-member FQE: K=10 uniform actions in
  [-1,1], per-member logsumexp penalty, shared batch, validation plain TD;
  prior behavior unchanged at α=0.
- Hopper dev seeds 84–85 pilot: plain F16_mean −476.2; CQL α=0.1 +108.7,
  α=1 +66.6, α=5 +152.0. All passed the pre-registered collapse-reduction
  criterion. **α=0.1 selected** (smallest pass, least Q inflation: q mean 761
  vs α=1 4367 and α=5 20315).
- Dev confirmation (Hopper 84–89, 6 seeds): B=3216.9; plain F16_mean
  −860.9 [−1283.5,−462.3] → CQL **+59.4 [−35.8,202.3]**; minQ −18.2,
  lcb2 +15.5, A16_lcb2 −3.1, soft +37.4. All CQL CIs cross zero; no positive
  gain claim.

### Hopper Holdout (seeds 96–107, 12 actors)

16-step takeover scorer window, 64 starts/model, paired bootstrap 20,000.
CQL compared with Stage 13.3 Step 1.1 plain-FQE raw results on the same
starts.

| Scorer | plain FQE (Δ vs B) | CQL α=0.1 (Δ vs B) | CQL−plain [95% CI] |
|---|---:|---:|---:|
| F16_mean | −719.5 [−1139.9,−369.0] | +50.4 [−52.0,157.6] | **+769.9 [431.7,1174.1]**, 12/12 |
| F16_minQ | −373.3 [−643.3,−133.9] | +19.4 [−70.4,108.4] | +392.6 [171.7,644.5], 11/12 |
| F16_lcb2 | −236.0 [−464.8,−36.2] | +52.4 [−38.0,155.6] | +288.3 [106.1,507.0], 10/12 |
| A16_lcb2 | −227.9 [−460.6,−30.7] | +103.8 [10.5,212.1] | +331.7 [152.0,554.1], 11/12 |
| F16_soft | −406.3 [−715.8,−141.2] | +34.2 [−53.4,126.8] | +440.5 [192.1,735.2], 11/12 |
| F16_iqlQ | −473.2 [−730.0,−227.3] | −628.4 [−1025.7,−298.6] | −155.1 [−589.6,203.7] |
| R16 | +23.2 [−58.9,107.8] | +23.2 (identical) | 0 |

B = 2837.5. CQL removes the Hopper short-window collapse and beats plain FQE
on F16_mean in 12/12 models; IQL twin-Q remains bad and R16 is unchanged.
`A16_lcb2`'s raw CI excludes zero but Step 2.1 had no pre-registered family,
so this is exploratory. Q mean and ensemble std remain inflated vs plain FQE.

### Walker / HalfCheetah tradeoff (dev 84–89, 6 actors)

| Cell | Scorer | plain FQE | CQL α=0.1 |
|---|---|---:|---:|
| Walker (B=6044.6) | F16_mean | −789.1 [−1226.8,−363.1] | −105.0 [−267.4,43.3] |
| Walker | F16_lcb2 | −338.7 [−579.3,−117.3] | −101.3 [−237.4,−14.4] |
| Walker | F16_soft | −410.9 [−709.3,−156.5] | −279.6 [−519.0,−92.9] |
| HalfCheetah (B=5057.9) | F16_mean | −15.5 [−55.6,21.0] | −39.6 [−68.8,−10.2] |
| HalfCheetah | F16_minQ | −2.7 [−29.2,24.3] | −44.6 [−80.2,−9.4] |
| HalfCheetah | F16_soft | −36.7 [−76.3,0.1] | −79.2 [−111.4,−48.1] |

CQL cuts Walker F16_mean collapse by about 684 points but does not eliminate
it. On short-window HalfCheetah it turns a near-neutral plain-FQE scorer into
a significantly negative one: conservative training costs non-termination
return.

### dense1 full-episode tradeoff (dev 84–89)

| Cell | B | plain F_H0 | CQL α=0.1 F_H0 |
|---|---:|---:|---:|
| HalfCheetah dev | 5057.9 | **+937.5 [838.7,1027.9]** | **−2307.7 [−2631.7,−1985.9]**, 0/6 |
| Hopper dev | 3216.9 | **−2930.9 [−3297.5,−2505.9]**, 0/6 | **−1599.6 [−1880.2,−1286.2]**, 0/6 |

CQL destroys the HalfCheetah dense1 positive scaling. Hopper dense1 improves
by ~1331 points but remains catastrophically negative. The Hopper short-window
fix does not survive a full episode.

## Step 2.2 — AntMaze gate

- Data prepared: D4RL v2 umaze and medium-diverse HDF5 → 29-obs/8-action npz.
  Corrected raw HDF5 trajectory statistics (see AntMaze report and protocol
  errata): umaze 1427 trajectories, 413 (28.9%) with ≥1 success, 8727 success
  events; medium-diverse 1000 trajectories, 113 (11.3%) with ≥1 success,
  1959 success events. Earlier 10154/2959 "episode" counts are withdrawn.
- Base policy: Kostrikov-style IQL, 1M steps, tau=.9, beta=10, hidden 256,
  gamma=.99, lr=3e-4, seed 134; no hyperparameter sweep (per protocol).
- Initial v4 evaluation: 0%/0%, **invalid** because v4 obs/goal, maps and Ant
  dynamics are not D4RL v2 compatible.
- Validated adapter: D4RL 1.1 ant.xml dynamics (dt 0.1 s, torque ±30 for
  normalized actions), D4RL U_MAZE_TEST / BIG_MAZE_TEST maps (rows flipped for
  Gymnasium's y-axis), 29-D qpos+qvel observations translated to R origin,
  D4RL reset/goal noise, success radius 0.5; first-step action replay matches
  D4RL data to ~0.0025 max absolute error.
- Valid gate result (64 resets):
  - umaze: **62.5%** (40/64, Wilson 95% CI 50.3–73.3%) vs threshold 75% → **FAIL**
  - medium-diverse: **0%** (0/64, 95% CI 0–5.7%) vs threshold 55% → **FAIL**
- Per protocol, no 6–12 seed AntMaze expansion, short-window probes, HR-Search
  or F_H0 were run. TD3+BC was not run; IQL was the first gate and failed.
  AntMaze is excluded from the main table. This gate failure is for this IQL
  configuration, not proof that AntMaze or a better-tuned base policy cannot
  pass.

## What was not done

- Holdout G4/L16 comparisons for CQL ("if resources permit"; not run).
- Full IDQL/SfBC baselines (only F16_soft and F16_iqlQ proxies exist; no
  modern IDQL/SfBC claim).
- Walker CQL dense1 F_H0; Holdout dense1 CQL beyond the Hopper short window.
- AntMaze TD3+BC, 6–12 seeds, and search experiments (blocked by gate fail).
- Any multiple-comparison family for CQL Holdout; it remains exploratory.

## Reproduction map

```text
STAGE134_PHASE2_PROTOCOL.md             pre-registration (commit 3d1a760)
STAGE134_PHASE2_PROTOCOL_ERRATA.md      post-hoc protocol/data corrections
STAGE134_CQL_PILOT_RESULTS.md           α pilot; α=0.1 selected
STAGE134_CQL_CONFIRM_RESULTS.md         Hopper dev 84–89 confirmation
STAGE134_CQL_HOLDOUT_RESULTS.md         Hopper Holdout 96–107
STAGE134_CQL_TRADEOFF_RESULTS.md        Walker/HC dev short-window tradeoff
STAGE134_CQL_DENSE1_RESULTS.md          HC/Hopper dev dense1 tradeoff
STAGE134_ANTMAZE_GATE_RESULTS.md        valid AntMaze gate + adapter validation
docs/results/stage134_*/*.csv|json     summaries and eval outputs
scripts/stage130/antmaze_d4rl_env.py    D4RL-compatible AntMaze re-implementation
```

Key commits: `3d1a760` (protocol), `2b4284d` (CQL pilot eval + AntMaze data),
`51c16c2` (alpha pilot), `bb11b97` (6-seed confirmation), `0cf285d` (Holdout
eval scripts), `babd472` (Holdout result + first AntMaze diagnosis),
`34c134b`/`27a41bd` (Walker/HC tradeoff), `ff122ce` (dense1 tradeoff), and the
AntMaze compatibility/gate commit containing this report.

## Bottom line

CQL α=0.1 is a **Hopper short-window safety mechanism, not a general
safe-search solution**. The Phase 2 evidence supports reporting the tradeoff
and the failed AntMaze gate honestly; it does not support claiming that
conservative FQE solves test-time search or that AntMaze is ready.
