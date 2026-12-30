# Stage 13.4 Phase 2 protocol — post-hoc errata

2026-12-30 · written after all Phase 2 results were read. The original
pre-registration is retained unchanged in `STAGE134_PHASE2_PROTOCOL.md`; this
note records what was wrong in it and what was done instead. No CQL endpoint,
alpha-selection rule, or AntMaze gate threshold was changed.

## Erratum 1 — D4RL v2 observation layout

The protocol said obs 29 = "gymnasium_robotics AntMaze observation (27) + goal
(2)". This is wrong. D4RL v2 AntMaze observations are raw `qpos(15)+qvel(14)`;
the goal is **not** in the 29-D observation. `gymnasium_robotics` AntMaze-v4
returns `observation` = `qpos[2:]+qvel` (27-D) and `desired_goal` separately.
An early gate evaluation that concatenated 27-D obs with `desired_goal` was
therefore invalid and returned 0%; it is archived under
`docs/results/stage134_antmaze_invalid_v4/` and is not used.

## Erratum 2 — `gymnasium_robotics` v4 is not D4RL-compatible AntMaze

The protocol called the v4 env "recovered D4RL-compatible". It is not:

- v4 default maps have no fixed R/G cells, randomize reset and goal cells, and
  do not use D4RL's U_MAZE_TEST / BIG_MAZE_TEST evaluation protocol;
- v4 Ant dynamics use timestep 0.01 s, dt 0.05 s and torque range ±150;
  D4RL ant.xml uses timestep 0.02 s, dt 0.1 s and policy actions mapped to
  torque range ±30;
- replaying D4RL dataset actions in v4 Ant does not match the next state.

A validated D4RL-compatible re-implementation on current MuJoCo was built
after the invalid run: `scripts/stage130/antmaze_d4rl_env.py`, using D4RL 1.1
`ant.xml` (motors rewritten to ctrlrange ±1 / gear 30), D4RL maps with rows
flipped to Gymnasium's y-axis convention, 29-D qpos+qvel observations, D4RL
reset/goal noise and 0.5 success radius. It is validated by
`antmaze_d4rl_validate.py` and short-horizon dataset action replay
(`antmaze_replay_check.py`). It is a D4RL-compatible re-implementation on
modern MuJoCo, not a bit-exact reproduction of old mujoco-py rollouts.

## Erratum 3 — D4RL v2 "episodes" and dataset success stats

The protocol/report described dataset counts from `terminals|timeouts` as
episodes and success rates. In the D4RL v2 HDF5, `terminals` (with reward 1)
mark repeated goal-reaching events inside continuing trajectories; trajectory
boundaries are `timeouts`. Corrected raw HDF5 statistics:

- umaze-v2: 1427 trajectories, 413 trajectories with ≥1 success (28.9%),
  8727 success events, mean trajectory return 6.12.
- medium-diverse-v2: 1000 trajectories, 113 with ≥1 success (11.3%),
  1959 success events, mean trajectory return 1.96.

The earlier 10154/2959 "episode" counts and 85.9%/66.2% "success" numbers are
withdrawn. For training, `prepare_antmaze_dataset.py` split at every
`terminal|timeout` into pseudo-episodes and split those 90/10; that split is
not a true trajectory split. Training uses the stored terminal mask and
transition data; the val split was logging-only.

## Effect on Phase 2 conclusions

- Step 2.1 CQL: protocol, alpha pilot, selection of α=0.1, dev confirmation,
  Holdout comparison and tradeoff/dense1 diagnostics are unaffected.
- Step 2.2 AntMaze: gate thresholds (umaze ≥75%, medium-diverse ≥55%) and
  64-reset/single-seed gate rule were unchanged. Under the validated adapter
  the IQL gate fails (umaze 62.5%, medium-diverse 0%); per protocol no
  6–12 seed expansion or search probes were run.
