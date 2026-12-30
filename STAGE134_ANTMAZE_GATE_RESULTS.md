# Stage 13.4 AntMaze gate — invalid evaluation due environment mismatch

2026-12-30 · IQL trained 1M on converted D4RL v2 data; initial gate eval used
`gymnasium_robotics` AntMaze-v4. **Do not interpret the 0% as a valid base-policy
gate result.**

## What was done

- Downloaded D4RL v2 HDF5 (TFDS `ant_maze_v2` URLs):
  - `antmaze-umaze-v2` (10154 episodes, 8727 success; 85.9% success, mean ret .86)
  - `antmaze-medium-diverse-v2` (2959 episodes, 1959 success; 66.2%, mean ret .67)
- Converted to 29-obs / 8-action npz (qpos+qvel; episode-level 90/10; terminals
  kept) in `data/stage134/antmaze_{umaze,medium_diverse}`.
- Trained Kostrikov-IQL (1M steps, tau=.9, beta=10, raw advantage clamp100) for
  one seed (134); logs show q/v loss near 0 for umaze and q~3.65 for medium.
- Evaluated 64 starts with `AntMaze_UMaze-v4` / `AntMaze_Medium_Diverse_GR-v4`:
  success **0%** for both.

## Why 0% is invalid

The installed `gymnasium_robotics` v4 AntMaze is **not observation/goal compatible**
with the D4RL v2 dataset:

- D4RL observations: 29 = raw qpos(15)+qvel(14), absolute x/y; **goal is not in
  obs** (D4RL sets it separately).
- gymnasium_robotics v4 returns dict(observation=27, desired_goal=2); obs layout
  differs (27-dim Ant obs, no absolute qpos x/y in the same order).
- D4RL umaze goal is `(1.8, 9.74)`; the v4 env's reset goal is
  `(-0.46, -4.92)` on a differently scaled U-maze (and the gym U_MAZE has no
  fixed G cell unless explicit options are used).
- Therefore a D4RL-policy evaluated by feeding gymnasium v4 obs/goal is out of
  distribution; 0% says nothing about whether IQL learned the D4RL task.

## Gate status

**AntMaze gate: NOT PASSED / NOT ESTABLISHED** (evaluation invalid). Do not add
AntMaze to the main paper on this result. To proceed, one needs a D4RL-native
AntMaze environment (original `d4rl` + mujoco-py or Minari `recover_environment`
with the matching dataset) or an explicitly verified coordinate/observation
wrapper.

## Files

```text
STAGE134_ANTMAZE_GATE_RESULTS.md
docs/results/stage134_cql_holdout/antmaze_eval_{umaze,medium_diverse}.json
data/stage134/antmaze_{umaze,medium_diverse}/...
checkpoints/stage134_antmaze/iql_antmaze_{umaze,medium_diverse}_s134.pt
```
