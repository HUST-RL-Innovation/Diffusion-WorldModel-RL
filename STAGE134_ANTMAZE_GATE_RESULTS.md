# Stage 13.4 AntMaze gate — valid IQL gate fails

2026-12-30 · branch `stage13.4-phase2` · D4RL v2 `antmaze-umaze-v2` and
`antmaze-medium-diverse-v2` · 1M-step Kostrikov-style IQL (seed 134) · 64
evaluation resets · success radius 0.5 · gate thresholds umaze ≥75%,
medium-diverse ≥55%.

## Result

| Task | IQL success | Wilson 95% CI | Gate threshold | Gate |
|---|---:|---:|---:|---|
| umaze | **40/64 = 62.5%** | [50.3%, 73.3%] | ≥75% | **FAIL** |
| medium-diverse | **0/64 = 0%** | [0%, 5.7%] | ≥55% | **FAIL** |

- Mean episode length: umaze 428.6 / 700; medium-diverse 1000.0 / 1000.
- Mean sparse return equals success rate (0/1 reward on success).
- Rollouts from origin: the umaze policy reaches the goal corridor in 40/64
  seeds; the medium-diverse policy moves toward (3,8), (2,4), or (0.8,17.6)
  and never reaches the evaluation goal around (20,20) in 64/64 resets.
- **AntMaze gate: FAIL.** Per protocol we did not run 6–12 seed expansion,
  AntMaze short-window probes, HR-Search, or F_H0. AntMaze is not added to the
  Phase 2 main table.
- TD3+BC was not trained: the protocol allowed IQL and/or TD3+BC; IQL was the
  first base-policy gate and failed. No hyperparameter sweep was run.

## Initial v4 evaluation was invalid (kept for the record)

The first gate attempt used `gymnasium_robotics` `AntMaze_UMaze-v4` /
`AntMaze_Medium_Diverse_GR-v4` and got 0% for both. That result is **invalid**
and is archived in `docs/results/stage134_antmaze_invalid_v4/`:

- D4RL observations are 29-D `qpos(15)+qvel(14)`; v4 returns dict(27-D obs,
  desired_goal 2) whose 27-D obs is `qpos[2:]+qvel`. Concatenating v4 obs with
  `desired_goal` is not the D4RL observation.
- v4 default maps have no fixed G/R cell and randomize reset/goal cells; the
  D4RL evaluation maps use fixed U_MAZE_TEST / BIG_MAZE_TEST cells, scale 4,
  reset at the R cell and sample the goal around the single G cell.
- Most importantly, the Ant dynamics differ: D4RL `ant.xml` uses
  `timestep=0.02`, `frame_skip=5` (dt=0.1 s) and actuator `ctrlrange=[-30,30]`
  with an action wrapper mapping policy actions in [-1,1] to ±30. Gymnasium
  Ant uses `timestep=0.01`, dt=0.05 s and gear=150 (torque ±150). Replaying
  D4RL dataset actions in the v4 Ant fails immediately.

## Validated D4RL-compatible re-implementation

Because `d4rl`/`mujoco-py` is not installable in this environment, the gate
uses a documented adapter on current MuJoCo:

- `scripts/stage130/antmaze_d4rl_env.py`:
  - D4RL 1.1 `ant.xml` (`scripts/stage130/assets/ant_d4rl.xml`), only rewriting
    motors to `ctrlrange=[-1,1]`, `gear=30` so policy actions in [-1,1] produce
    D4RL-equivalent torques ±30; timestep 0.02 and Gymnasium frame_skip 5 give
    dt=0.1 s.
  - D4RL U_MAZE_TEST / BIG_MAZE_TEST walls, scale 4; map rows reversed because
    Gymnasium's maze y axis is opposite to D4RL's row-major y axis.
  - 29-D observation = qpos+qvel translated so the R cell is (0,0); R->G is +y
    as in D4RL.
  - Reset at the R cell with qpos U(-0.1,0.1), qvel N(0,0.1); per-reset goal
    around G with D4RL 1.1 `goal_sampler` noise U(0,1.0)+U(0,0.5) per axis;
    sparse reward and termination within 0.5 of the goal.
- `scripts/stage130/antmaze_d4rl_validate.py` (`validate_d4rl.json`):
  - Obs dim 29; fixed R/G cells (1 each); goal centers in D4RL coordinates:
    umaze (0,8), medium-diverse (20,20).
  - 64 env resets: xy mean (−0.007, −0.008), std (0.061, 0.055), range ±0.1;
    z mean 0.757. Raw umaze dataset starts: xy mean (−0.0006, 0.0023), std
    (0.058, 0.057), z 0.748. (Medium-diverse dataset trajectories are
    multistart by construction; D4RL's registered evaluation config uses
    `non_zero_reset=False` and therefore resets to R, as our adapter does.)
  - Goal means (0.77, 8.76) and (20.77, 20.76); dataset terminal-position means
    (0.55, 9.11) and (20.41, 21.06), consistent with those G cells.
  - `scripts/stage130/antmaze_replay_check.py` (`replay_check.json`): replaying
    D4RL actions from dataset states gives first-step max absolute error
    0.0025 (umaze) / 0.0028 (medium) and first-step xy error 1e-4. First-10
    mean xy error is 0.019 / 0.0016; first-50 is 0.735 / 0.323. The Ant is
    chaotic, so long-horizon replay diverges; the short horizon confirms the
    action scaling, dt, observation layout and coordinate translation.
- This is a D4RL-compatible re-implementation on modern MuJoCo, not a bit-exact
  reproduction of old mujoco-py rollouts. The gate failure above is the valid
  result of this adapter; the earlier v4 0% result is not used.

## Dataset statistics correction

The earlier version of this report (and `prepare_antmaze_dataset.py`'s manifest)
treated each `terminals` flag as an episode boundary. In the D4RL v2 HDF5,
`terminals`/reward=1 mark repeated goal-reaching events **inside continuing
trajectories**; true trajectory boundaries are `timeouts`. The corrected raw
HDF5 statistics are:

| Dataset | Transitions | Trajectories | Trajectories with ≥1 success | Success events | Mean trajectory return | Success-trajectory mean return |
|---|---:|---:|---:|---:|---:|---:|
| umaze-v2 | 1,000,000 | 1427 | 413 (28.9%, 95% CI 26.7–31.4%) | 8727 | 6.12 | 21.13 |
| medium-diverse-v2 | 1,000,000 | 1000 | 113 (11.3%, 95% CI 9.5–13.4%) | 1959 | 1.96 | 17.34 |

The previous "10154 episodes / 8727 success (85.9%)" and "2959 / 1959 (66.2%)"
numbers were `success_events / (success_events + timeouts + 1)`; they are
withdrawn and are not success rates or mean returns.

`prepare_antmaze_dataset.py` split the transition stream at every
`terminal|timeout` into pseudo-episodes and split those 90/10 (seed 134) for
the IQL run. This preserves transition data and the terminal mask used in
training; the split is not a true-episode split, and train/val share some
trajectories. Validation was used for logging only, not model selection.
The trained actors and gate evaluation are unchanged.

## Conclusion

The AntMaze base-policy gate fails for this 1M IQL configuration. This shows
that the required base-policy competence was not demonstrated under the
pre-registered thresholds; it is not evidence that AntMaze is unsolvable or
that a better-tuned IQL/TD3+BC could not pass. Per protocol, AntMaze remains
outside the paper's main claims.

## Files

```text
STAGE134_ANTMAZE_GATE_RESULTS.md
STAGE134_PHASE2_PROTOCOL_ERRATA.md
scripts/stage130/antmaze_d4rl_env.py
scripts/stage130/antmaze_d4rl_validate.py
scripts/stage130/antmaze_replay_check.py
scripts/stage130/antmaze_eval.py
scripts/stage130/assets/ant_d4rl.xml
docs/results/stage134_antmaze/eval_{umaze,medium_diverse}.json
docs/results/stage134_antmaze/{validate_d4rl,replay_check}.json
docs/results/stage134_antmaze_invalid_v4/eval_{umaze,medium_diverse}.json
data/stage134/antmaze_{umaze,medium_diverse}/...
checkpoints/stage134_antmaze/iql_antmaze_{umaze,medium_diverse}_s134.pt
```
