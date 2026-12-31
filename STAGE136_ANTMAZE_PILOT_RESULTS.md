# Stage 13.6 Phase 3A — AntMaze s134 single-seed pilot: gates PASS

2026-12-31 · branch `stage13.6-ccfa` · s134 only (pilot, excluded from 3B) ·
D4RL-v2-compatible AntMaze · IQL reward shift −1, Gaussian actor ·
64 resets per cell · start `U{5..24}` unless marked mid.

## 1. Three de-risking gates — all PASS

### Gate 1 — FQE calibration

100k plain FQE **failed** on umaze (`val_td_rmse=5.579 > 5.0`), while
medium-diverse passed (1.214).  The failure, validation-selected 15k fix, and
selected α are recorded in `STAGE136_ANTMAZE_PILOT_ERRATA.md`; the 100k
checkpoints are preserved under `plain_100k/`.  Corrective 15k models:

| model | umaze q / TD / gap | medium q / TD / gap | result |
| :--- | :--- | :--- | :--- |
| plain 15k | −51.227 / 4.502 / −0.438 | −70.770 / 1.086 / −0.457 | PASS |
| CQL margin α=.005, 15k | −50.172 / 4.564 / **+4.288** | −70.856 / 1.112 / **+9.357** | **PASS, selected** |
| CQL margin α=.010, 15k | −49.769 / 4.725 / +14.875 | −71.570 / 1.297 / +21.107 | PASS (not selected) |

IQL training Q means: umaze −50.722, medium-diverse −75.362.  α=.005 is the
smallest passing α; it is used for `CQL_F_H0` in the pilot probes.  α=.05 was
not run because α=.005 already passed both tasks.

### Gate 2 — DDPM proposal sanity (umaze, 64 resets)

| arm | success | Wilson 95% CI | flip_frac | stall_all |
| :--- | ---: | ---: | ---: | ---: |
| B (current checkpoint) | **58/64 = 90.6%** | [81.0, 95.6] | 0.043 | 0.094 |
| R16 (16 random DDPM replacements) | **51/64 = 79.7%** | [68.3, 87.7] | 0.058 | 0.203 |

B ≥75% and R16 ≥10% → PASS; the 50k DDPM is not underfit.  Stage 13.5's saved
umaze 85.9% is not reproducible from the current rewritten checkpoint (current
recheck: 90.6%; medium: 73.4% vs old 71.9%).  Both pass the original gates;
see erratum Addendum 2 and the checkpoint hash.  All Stage 13.6 numbers use the
current deterministic checkpoint.

### Gate 3 — completeness of physical probes

16 short-window shards +16 dense1 shards (both tasks, 64 resets each) plus
8+8 medium-diverse mid-start shards completed and passed integrity checks;
`phase3a_gate.json` has `all_pass=true`.

## 2. Short-window early results (64 resets each; 16 consecutive opportunities)

| task | arm | success % | Δ vs B (pp) [95% CI] | flip_frac | stall_all | min goal dist |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| umaze | B | 90.6 | — | 0.043 | 0.094 | 1.07 |
| umaze | R16 | 79.7 | −10.9 [−21.9, 0.0] | 0.058 | 0.203 | 1.51 |
| umaze | F1 | 89.1 | −1.6 [−10.9, 7.8] | 0.073 | 0.109 | 1.21 |
| umaze | F16 | 84.4 | −6.2 [−15.6, 3.1] | 0.115 | 0.156 | 1.57 |
| umaze | A16 | 84.4 | −6.2 [−15.6, 3.1] | 0.115 | 0.156 | 1.57 |
| umaze | G4_true4 | 84.4 | −6.2 [−17.2, 4.7] | 0.069 | 0.156 | 1.31 |
| umaze | L16 | 81.2 | −9.4 [−20.3, 0.0] | 0.103 | 0.188 | 1.80 |
| umaze | F16s5 | 82.8 | −7.8 [−17.2, 1.6] | 0.060 | 0.172 | 1.38 |
| umaze | Burst | 84.4 | −6.2 [−17.2, 4.7] | 0.080 | 0.156 | 1.32 |
| medium | B | 73.4 | — | 0.161 | 0.266 | 4.27 |
| medium | R16 | 68.8 | −4.7 [−20.3, 10.9] | 0.170 | 0.312 | 4.79 |
| medium | F1 | 59.4 | −14.1 [−29.7, 1.6] | 0.191 | 0.406 | 5.60 |
| medium | F16 | 79.7 | **+6.2 [−7.8, 20.3]** | 0.089 | 0.203 | 3.56 |
| medium | A16 | 79.7 | **+6.2 [−7.8, 20.3]** | 0.099 | 0.203 | 3.93 |
| medium | G4_true4 | 65.6 | −7.8 [−23.4, 7.8] | 0.101 | 0.344 | 6.66 |
| medium | L16 | 56.2 | −17.2 [−32.8, −1.6] | 0.224 | 0.438 | 6.54 |
| medium | F16s5 | 67.2 | −6.2 [−21.9, 9.4] | 0.144 | 0.328 | 3.94 |
| medium | Burst | 76.6 | +3.1 [−12.5, 18.8] | 0.112 | 0.234 | 3.65 |

- **Short-window F16 does not collapse AntMaze.**  Umaze is −6.2 pp (CI
  crosses 0); medium-diverse is +6.2 pp (CI crosses 0).  On medium-diverse,
  Q-max selection at the early turn actually improves success and lowers flip
  rate (0.161→0.089) and stall rate (0.266→0.203); small-N CIs include zero.
- Mid-episode medium-diverse start (`U{50..149}`, 64 resets): B 73.4%; F16
  75.0% (+1.6 pp [−10.9,14.1]); A16 67.2%; R16 70.3%; G4 73.4%; L16 73.4%;
  F16s5 70.3%; Burst 75.0%; F1 75.0%.  Early-turn F16 effect is not a global
  mid-episode effect.
- These are **not** like MuJoCo Hopper/Walker, where the same 16-step F16
  collapses success/return.  AntMaze's gentle-torque navigation has no
  fall-termination and no early short-window collapse.

## 3. Full-horizon dense1 results (every step from start to episode end)

| task | arm | success % [95% CI] | mean length | flip_frac | stall_all | min goal dist |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| umaze | B | **90.6 [81.0,95.6]** | 214.5 | 0.043 | 0.094 | 1.07 |
| umaze | F_H0 | **0.0 [0.0,5.7]** | 700.0 | 0.063 | **1.000** | 7.85 |
| umaze | L_H0 | **53.1 [41.1,64.8]** | 589.0 | 0.099 | 0.469 | 1.69 |
| umaze | CQL_F_H0 | **0.0 [0.0,5.7]** | 700.0 | 0.068 | **1.000** | 7.94 |
| umaze | IDQL_exp90 | **0.0 [0.0,5.7]** | 700.0 | 0.061 | 0.906 | 6.86 |
| medium | B | **73.4 [61.5,82.7]** | 518.3 | 0.161 | 0.266 | 4.27 |
| medium | F_H0 | **0.0 [0.0,5.7]** | 1000.0 | 0.006 | **1.000** | 24.33 |
| medium | L_H0 | **3.1 [0.9,10.7]** | 991.2 | 0.053 | 0.906 | 2.31 |
| medium | CQL_F_H0 | **0.0 [0.0,5.7]** | 1000.0 | 0.009 | **1.000** | 25.59 |
| medium | IDQL_exp90 | **0.0 [0.0,5.7]** | 1000.0 | 0.012 | 0.984 | 22.07 |

- **Full-horizon Q-max search catastrophically destroys navigation**:
  `F_H0` 0% on both tasks; calibrated `CQL_F_H0` also 0%; `IDQL_exp90` 0%.
  `L_H0` (nearest 4) is the only partial rescue: 53.1% umaze (still −37.5 pp
  vs B), 3.1% medium.
- **The failure mode is stalling, not flipping.**  On medium-diverse F_H0's
  flip fraction is **lower** than B (0.006 vs 0.161), while stall_all rises
  from 0.266 to 1.000 and mean minimum goal distance increases from 4.27 to
  24.33.  Agents are not flipping; they are failing to make progress and
  drifting/sticking away from the goal.  On umaze the same pattern holds
  (stall 0.094→1.000; min goal dist 1.07→7.85; flip only 0.043→0.063).
- Mid-episode medium-diverse dense1 (64 resets) replicates: B 73.4%; F_H0 0%;
  CQL_F_H0 0%; IDQL_exp90 0%; L_H0 9.4%; stall 90.6–100%.  The collapse is not
  a start-turn artifact.
- **Cross-domain physical spectrum** now has three regimes: (i) Hopper: early
  short-window termination collapse; (ii) Walker: delayed physical instability
  / local limit-cycle with substantial termination-free component; (iii)
  AntMaze: no fall termination, short-window search benign/task-dependent,
  full-horizon Q-max collapses into stalling/wall-sticking with no increase in
  flips; HalfCheetah: no termination/hazard and positive full-horizon scaling.
  The failed structure is not simply "termination" or "flipping"; it is the
  closed-loop interaction of search pressure, horizon, and the task's physical
  failure basin.

## 4. Interpretation and limits

![AntMaze s134 pilot success and physical diagnostics](docs/results/stage136_antmaze/antmaze_pilot_success_physical.png)

- This strongly supports the roadmap's **case ②** (finer physical boundary):
  AntMaze short-window F16 is not a collapse; full-horizon dense1 is a
  near-total success collapse driven by stalling, not flipping.  H-AM2's
  "flipping" component is **not** supported at s134; stall is.
- Stage 13.6 does not claim that CQL or IDQL solves dense1 in AntMaze: both
  are 0% in dense1, same as plain `F_H0`.  Locality `L_H0` is the only partial
  mitigation, and only on umaze.
- The s134 pilot is single-seed (64 resets) and uses a corrected 15k FQE recipe
  after a 100k gate failure; old Stage 13.5 B numbers are not reproducible from
  the current rewritten checkpoint.  No confirmatory claim rests on s134.
- Phase 3B (new seeds s135–s142, n=8, both tasks, same arms and an 18-test
  Holm family) was launched after these gates; see
  `STAGE136_ANTMAZE_PROTOCOL.md`.  Mid-start is secondary there.

## 5. Artifacts

```text
STAGE136_ANTMAZE_PILOT_RESULTS.md
STAGE136_ANTMAZE_PILOT_ERRATA.md
STAGE136_ANTMAZE_PROTOCOL.md
docs/results/stage136_antmaze/{probe_summary_all.csv,phase3a_gate.json}
runs/stage136_antmaze/phase3a_gate.json
runs/stage136_antmaze/probes/raw/...
checkpoints/stage136_antmaze/{plain,margin_a0.005,margin_a0.01,plain_100k,diff}/...
```
