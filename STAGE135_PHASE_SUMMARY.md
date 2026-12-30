# Stage 13.5 — summary and CCF-A handoff

2026-12-30/31 · branch `stage13.5-cql-fix` (latest commits `5c4312b`,
`3094b08`, `da6a2f9`, `94fce11`) · all work on the Stage 13.5
debug-audit-and-roadmap brief.

## Outcome in one paragraph

Stage 13.5 fixed two implementation bugs that invalidated parts of Stage 13.4
(CQL raw-Q/upward-inflation; IQL `F16_iqlQ` random-Q loading), completed the
correct IDQL/SfBC Holdout baselines and full-horizon trace, and rebuilt the
calibrated CQL frontier. **Calibrated CQL margin 0.01 removes most
short-window Hopper/Walker collapse, preserves (and slightly increases)
HalfCheetah dense1 positive scaling, and beats plain FQE on Hopper Holdout
12/12 — but it does not rescue Hopper/Walker dense1 collapse.** Separately,
the fixed AntMaze IQL (r−1, Gaussian actor, true timeout split) **passes the
strict one-shot gate: umaze 85.9%, medium-diverse 71.9%**. The CCF-A AntMaze
expansion is now open, but its 6–12 seed DDPM/FQE/probe campaign has not yet
been run.

## 1. Audit and retractions

See `STAGE135_ERRATA_AND_AUDIT.md`.

- **CQL bug:** old CQL used raw `q_all` (10× scaled) and omitted `q_data` from
  the logsumexp, causing unbounded upward Q inflation. All old
  `stage134_cql*` scalar results are retracted.
- **F16_iqlQ bug:** `load_actor` left IQL q1/q2/v random; old Stage 13.3/13.4
  F16_iqlQ rows are retracted. `load_actor` now loads q1/q2/v; corrected
  full-IQL greedy-N32 results are in Task 2.
- **AntMaze bug C (carried from 13.4):** dataset split/reward/actor fixes are
  in Task 3.

## 2. Task 1 — calibrated CQL

Reports: `STAGE135_CQL_CALIBRATION_RESULTS.md`,
`STAGE135_CQL_FIX_RESULTS.md`.

- 100k calibration gate (Hopper s84): plain q_mean 363.985; **margin 0.01**
  q=374.60 (1.029×), TD RMSE 0.781, gap 15.5; **cql_h 0.02** q=374.67
  (1.029×), TD RMSE 0.878, gap 10.6. Stronger α (margin 0.05/0.2/1.0,
  cql_h 0.1) fail the non-inflation gate.
- **Dev short-window (6 seeds):**
  - Hopper F16_mean: plain −860.9 → margin **−122.9 [−277.3,22.0]**;
    CQL−plain **+737.9 [327.0,1173.9], 6/6**; F16_lcb2 +41.3, A16_lcb2 +18.1.
  - Walker F16_mean: plain −789.1 → margin **−75.3 [−230.5,72.7]**;
    CQL−plain **+713.8 [347.9,1124.2], 6/6**; lcb2 −98.1.
  - HalfCheetah F16_mean: plain −15.5 → margin −37.8 [−94.8,1.7];
    CQL−plain −22.4 [−92.9,31.0]; lcb2/A16 near zero.
  - cql_h 0.02 (all 3 tasks): Hopper F16_mean −210.8 [−453.2,−1.1],
    CQL−plain +650.1 [332.7,1011.4], 6/6; Walker −125.8 [−311.5,12.8],
    CQL−plain +663.3 [247.2,1112.5], 5/6; HalfCheetah −5.9 [−32.7,21.7],
    CQL−plain +9.5 (neutral). Both alphas give the same qualitative picture.
- **Dev dense1 F_H0:**
  - Hopper plain 286.0 → margin 1559.2, still **−1657.7 [−1994.4,−1287.6]**,
    0/6.
  - Walker plain 273.8 → margin 1316.3, still **−4728.3 [−5200.9,−4261.3]**,
    0/6.
  - HalfCheetah plain **+937.5** → margin **+1131.8 [1086.8,1177.8]**;
    CQL−plain **+194.3 [123.9,277.9], 6/6** — positive scaling preserved.
  - cql_h dense1: Hopper 1422.7 (Δ−1794.2), CQL−plain +1136.7, still
    collapses; Walker 642.8 (Δ−5401.8), CQL−plain +369.0 [98.2,668.3], still
    collapses; HalfCheetah **+1113.1 [1046.6,1162.5]**, CQL−plain +175.6
    [58.6,282.0], 6/6 — positive scaling preserved.
- **Hopper Holdout 96–107 (12 seeds):**
  - Short-window F16_mean: plain 2118.0 (−719.5) → margin **2852.5
    (+15.0 [−104.9,140.7])**; CQL−plain **+734.5 [387.1,1148.6], 12/12**;
    no CQL-vs-B significance (CI crosses zero).
  - Dense1 F_H0: plain 292.8 → margin 1425.8 (Δ−1411.7
    [−1788.2,−1025.2]); CQL−plain +1133.0 [997.3,1271.4]; still collapses.
- **Reading:** true CQL is a calibrated short-window safety critic, not a
  dense1 solution. The old HC-destroying tradeoff is not replicated; the
  remaining boundary is short-window vs full-episode collapse.

## 3. Task 2 — IDQL/SfBC and full-horizon trace

Reports: `STAGE135_IDQL_SFBC_RESULTS.md`, `STAGE135_TRACE_RESULTS.md`.

### IDQL / SfBC (Hopper/Walker/HC IQL Holdout 96–107)

- Old F16_iqlQ random-Q values retracted; corrected full-IQL greedy N32:
  Hopper 2120.7 (Δ−716.8), Walker 4791.7 (Δ−1248.0), HC 5034.4 (Δ−8.1).
- **IDQL expectile** on Hopper is neutral/safe: exp70 N32 +29.3
  [−60.9,123.6], exp90 N32 +10.6, exp70 N4 +52.6, greedy N4 −9.4; greedy N32
  collapses (−716.8). On Walker all arms are significantly below B; best
  expectile τ=.9 N32 is −370.6 [−618.2,−184.6], better than greedy N32
  (−1248.0) and R16 (−822.4) but not safe. HC: greedy N4/N32 ≈ neutral;
  expectile −61 to −111; SfBC β=5 +8.9 ns.
- **SfBC** is temperature-sensitive: Hopper β=.5 −33.4 ns, β=2 −406.3,
  β=5 −705.0; Walker all negative (−415.7, −720.7, −1058.0).
- No tested test-time baseline beats B on Walker; IDQL expectile is a
  harm-reduction mechanism, not a free improvement.

### Full-horizon trace (new simulation; removes k=25 cutoff)

- Holdout Hopper F16_mean survival is already 0.85 at k=50 (B 1.00), 0.76 at
  k=300, 0.40 at k=900; A3 health survival 0.83 at k=50, 0.53 at k=900.
- Holdout Walker F16_mean survival 0.99 at k=50, 0.96 at k=100, 0.90 at
  k=140, 0.85 at k=200, plateau ~0.81 (B ≥0.99); A3 health survival 0.93 at
  k=140, 0.85 at k=900. Walker onset is indeed missed by a 25-step window and
  is rarer (~20% vs ~60%), while among failures its median first-unhealthy
  time (~140) is earlier than Hopper's mixed distribution (~350); use the
  curves, not a single “Walker is later” claim.
- R16 is not benign on Walker: survival drops to 0.88 by k=50 (14.6% ever
  unhealthy), although final survival 0.85 is above F16_mean's 0.81.
- A3 controls: L16/F16s5 stay close to B; G4 intermediate; F16/A16 worst;
  Burst bad on Walker. Figure: `docs/results/stage135_trace/full_horizon_trace.png`.

## 4. Task 3 — AntMaze 1-shot gate: PASS

Report: `STAGE135_ANTMAZE_1SHOT_RESULTS.md`.

- IQL 1M seed 134, Kostrikov-IQL, reward shift −1, Gaussian actor, true
  timeout trajectories, D4RL-compatible environment, 64 resets:
  - umaze **55/64 = 85.9%** (Wilson CI 75.4–92.4%) vs ≥75% → **PASS**
  - medium-diverse **46/64 = 71.9%** (CI 59.8–81.4%) vs ≥55% → **PASS**
- The previous seed-134 62.5%/0% result is superseded.
- **Next stage (not yet run):** 6–12 seed IQL + DDPM + FQE expansion on both
  tasks; F1/F16/A16/G4_true4/L16/Burst probes; test the predicted physical
  instability basin (flipping/wall-sticking, selection-pressure collapse) and
  K/locality/spacing mitigation. This is the 5–7 day CCF-A campaign.

## 5. Explicit limitations

- CQL frontier: both alphas have full 3-task dev short-window/dense1; Hopper
  Holdout short/dense1 was run for margin 0.01 only (cql_h Holdout not run).
  No Holm-corrected family across CQL arms; report paired CIs and model wins,
  not a confirmatory multiple-comparison claim.
- AntMaze: one seed (134) and 64 starts pass; multi-seed/DDPM/FQE/probes are
  future work. Adapter is a validated D4RL-compatible re-implementation on
  modern MuJoCo, not old mujoco-py.
- IDQL/SfBC: zero-retrain test-time arms only; no new actor training; old
  F16_iqlQ retracted.

## 6. Commits / artifacts

- Branch: `stage13.5-cql-fix`.
- Commits: `5c4312b` (code + first Task 2/audit artifacts), `3094b08`
  (IDQL/SfBC, trace, calibration, AntMaze PASS), plus the final reports
  commit.
- Reports: `STAGE135_ERRATA_AND_AUDIT.md`, `STAGE135_CQL_CALIBRATION_RESULTS.md`,
  `STAGE135_CQL_FIX_RESULTS.md`, `STAGE135_IDQL_SFBC_RESULTS.md`,
  `STAGE135_TRACE_RESULTS.md`, `STAGE135_ANTMAZE_1SHOT_RESULTS.md`.
- Data: `docs/results/stage135_*`, `checkpoints/stage135_*`, `runs/stage135_*`.
