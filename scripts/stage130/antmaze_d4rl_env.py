"""D4RL-v2-compatible AntMaze evaluation with D4RL Ant dynamics.

Why this adapter exists
-----------------------
The D4RL v2 AntMaze HDF5 observation is 29-D = qpos(15) + qvel(14).  The
gymnasium_robotics AntMaze-v4 environment exposes obs27 = qpos[2:] + qvel in
"observation" and qpos[:2] in "achieved_goal".  Its raw maps, reset/goal
protocol and Ant dynamics also differ from the D4RL v2 evaluation setup.  The
most important dynamics differences are:

  * D4RL ant.xml: timestep=0.02, frame_skip=5 (control dt=0.1 s), motors have
    ctrlrange=[-30, 30].  The D4RL NormalizedBoxEnv maps a policy action
    a in [-1,1] to ctrl=30*a, i.e. torque range [-30,30].
  * Gymnasium ant.xml: timestep=0.01, frame_skip=5 (dt=0.05 s), motors have
    ctrlrange=[-1,1] and gear=150, i.e. torque range [-150,150].

Running a D4RL-trained policy with the Gymnasium Ant model therefore uses
different timestep and 5x larger torques.  This module reconstructs the D4RL v2
evaluation protocol:

  * Ant model: `assets/ant_d4rl.xml`, taken from D4RL 1.1
    `d4rl/locomotion/assets/ant.xml`, with only the actuators rewritten to
    ctrlrange=[-1,1] + gear=30 so policy actions in [-1,1] produce the same
    torques as D4RL's normalized action wrapper.  timestep=0.02 is unchanged;
    Gymnasium AntEnv uses frame_skip=5, giving the same dt=0.1 s.
  * maze maps: D4RL U_MAZE_TEST / BIG_MAZE_TEST with rows vertically reversed.
    D4RL's y increases with map row index (R at row 1, G at row 3/6), whereas
    Gymnasium's maze y points the opposite way; flipping rows preserves the
    physical R->G direction.  maze_size_scaling=4 as in D4RL.
  * observation: 29-D = qpos + qvel, translated so the R cell center is (0,0);
    this matches the D4RL observation frame numerically.
  * reset: every episode starts at the R cell center with D4RL-style
    qpos U(-0.1,0.1) and qvel N(0,0.1) noise (D4RL's non_zero_reset=False
    evaluation configuration).  The dataset has multistart trajectories for
    medium-diverse, but D4RL's registered evaluation env also resets to R.
  * goal: every reset samples around the single G cell with D4RL 1.1
    goal_sampler noise U(0,1.0)+U(0,0.5) per coordinate; v2_resets=True
    randomizes the target at each reset.  The goal is not in the observation,
    so the actor remains goal-unaware as during D4RL data collection.
  * sparse reward and termination when ||xy - goal|| <= 0.5.

This is a D4RL-compatible re-implementation on current MuJoCo, not a claim of
bit-exact reproduction of old mujoco-py numerics.  The adapter is validated by
`antmaze_d4rl_validate.py` (map/goal/reset protocol) and by replaying D4RL
dataset action trajectories through the D4RL ant model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco.ant_v4 import AntEnv
from gymnasium_robotics.envs.maze.maze_v4 import MazeEnv
from gymnasium_robotics.utils.mujoco_utils import MujocoModelNames

ASSET_DIR = Path(__file__).resolve().parent / "assets"
ANT_XML = ASSET_DIR / "ant_d4rl.xml"

# Copied from D4RL 1.1 d4rl/locomotion/maze_env.py (R/G markers preserved).
U_MAZE_TEST = [
    [1, 1, 1, 1, 1],
    [1, "r", 0, 0, 1],
    [1, 1, 1, 0, 1],
    [1, "g", 0, 0, 1],
    [1, 1, 1, 1, 1],
]

BIG_MAZE_TEST = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, "r", 0, 1, 1, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 1, 0, 0, 0, 1, 1, 1],
    [1, 0, 0, 1, 0, 0, 0, 1],
    [1, 0, 1, 0, 0, 1, 0, 1],
    [1, 0, 0, 0, 1, 0, "g", 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
]

MAPS = {"umaze": U_MAZE_TEST, "medium_diverse": BIG_MAZE_TEST}
# Gymnasium's maze y axis is opposite to D4RL's row-major y axis.  Flipping
# map rows preserves the R->G direction in the physical world while keeping
# the D4RL numeric observation convention after a simple translation.
EVAL_MAPS = {k: list(reversed(v)) for k, v in MAPS.items()}
MAX_EPISODE_STEPS = {"umaze": 700, "medium_diverse": 1000}
SUCCESS_RADIUS = 0.5
# D4RL 1.1 goal_sampler: 0.25*scale + 0.5*0.25*scale = 0.75*scale = 1.5 at scale 4.
GOAL_NOISE_MAX = 1.5
# D4RL eval reset: U(-0.1, 0.1) qpos noise and N(0, 0.1) qvel noise.
RESET_NOISE_SCALE = 0.1


class D4RLAntEnv(AntEnv):
    """Gymnasium AntEnv with D4RL control dt (0.02*5=0.1 s) metadata."""

    metadata = {**AntEnv.metadata, "render_fps": 10}


class D4RLAntMazeEnv(MazeEnv):
    """D4RL v2 AntMaze evaluation semantics on D4RL Ant dynamics."""

    def __init__(self, task: str):
        if task not in EVAL_MAPS:
            raise ValueError(f"unknown task {task!r}")
        if not ANT_XML.exists():
            raise FileNotFoundError(ANT_XML)
        self.task = task
        super().__init__(
            agent_xml_path=str(ANT_XML),
            maze_map=EVAL_MAPS[task],
            maze_size_scaling=4,
            maze_height=0.5,
            reward_type="sparse",
            continuing_task=False,
            reset_target=False,
        )
        self.ant_env = D4RLAntEnv(
            xml_file=self.tmp_xml_file_path,
            exclude_current_positions_from_observation=False,
            reset_noise_scale=RESET_NOISE_SCALE,
        )
        self._model_names = MujocoModelNames(self.ant_env.model)
        self.target_site_id = self._model_names.site_name2id["target"]
        self.action_space = self.ant_env.action_space
        obs_shape = self.ant_env.observation_space.shape
        self.observation_space = spaces.Dict(
            dict(
                observation=spaces.Box(
                    -np.inf, np.inf, shape=(obs_shape[0] - 2,), dtype="float64"
                ),
                achieved_goal=spaces.Box(-np.inf, np.inf, shape=(2,), dtype="float64"),
                desired_goal=spaces.Box(-np.inf, np.inf, shape=(2,), dtype="float64"),
            )
        )
        self._goal_center = np.array(self.maze.unique_goal_locations[0], dtype=np.float64)
        self._reset_center = np.array(self.maze.unique_reset_locations[0], dtype=np.float64)
        # D4RL coordinate frame: R cell center at (0, 0).  The flipped map
        # already matches D4RL's R->G y direction, so only translation is
        # needed (actions/physics are translation invariant).
        self.obs_shift = -self._reset_center.copy()

    def _get_obs(self, ant_obs: np.ndarray) -> dict:
        achieved_goal = ant_obs[:2]
        observation = ant_obs[2:]
        return {
            "observation": observation.copy(),
            "achieved_goal": achieved_goal.copy(),
            "desired_goal": self.goal.copy(),
        }

    def update_target_site_pos(self):
        self.ant_env.model.site_pos[self.target_site_id] = np.append(
            self.goal, self.maze.maze_height / 2 * self.maze.maze_size_scaling
        )

    def _to_d4rl_xy(self, xy) -> np.ndarray:
        """Convert v4 centered (x, y) to D4RL coordinates (R cell = origin)."""
        return np.asarray(xy, dtype=np.float64) + self.obs_shift

    def _from_d4rl_xy(self, xy) -> np.ndarray:
        """Inverse of _to_d4rl_xy."""
        return np.asarray(xy, dtype=np.float64) - self.obs_shift

    def reset(self, *, seed: Optional[int] = None, options=None):
        # MazeEnv.reset initializes the maze RNG and visualization target; it
        # does not reset ant_env.
        super().reset(seed=seed)
        n1 = self.np_random.uniform(0.0, 1.0, size=2)
        n2 = self.np_random.uniform(0.0, 0.5, size=2)
        g_center_d4rl = self._to_d4rl_xy(self._goal_center)
        self.goal = self._from_d4rl_xy(g_center_d4rl + n1 + n2)
        # D4RL v2 reset: R cell center + AntEnv U(-0.1,0.1) x/y noise.
        self.reset_pos = self._reset_center.copy()
        self.ant_env.init_qpos[:2] = self.reset_pos
        self.update_target_site_pos()
        ant_obs, info = self.ant_env.reset(seed=seed)
        obs = self._get_obs(ant_obs)
        info["success"] = bool(
            np.linalg.norm(obs["achieved_goal"] - self.goal) <= SUCCESS_RADIUS
        )
        return obs, info

    def compute_reward(self, achieved_goal, desired_goal, info) -> float:
        return float(np.linalg.norm(achieved_goal - desired_goal) <= SUCCESS_RADIUS)

    def compute_terminated(self, achieved_goal, desired_goal, info) -> bool:
        return bool(np.linalg.norm(achieved_goal - desired_goal) <= SUCCESS_RADIUS)

    def step(self, action):
        ant_obs, _, _, _, info = self.ant_env.step(action)
        obs = self._get_obs(ant_obs)
        reward = self.compute_reward(obs["achieved_goal"], self.goal, info)
        terminated = self.compute_terminated(obs["achieved_goal"], self.goal, info)
        truncated = self.compute_truncated(obs["achieved_goal"], self.goal, info)
        info["success"] = bool(
            np.linalg.norm(obs["achieved_goal"] - self.goal) <= SUCCESS_RADIUS
        )
        self.update_goal(obs["achieved_goal"])
        return obs, reward, terminated, truncated, info

    def policy_obs(self, obs_dict) -> np.ndarray:
        """Return the D4RL 29-D observation (qpos + qvel) for the policy."""
        xy = self._to_d4rl_xy(obs_dict["achieved_goal"])
        return np.concatenate(
            [xy, np.asarray(obs_dict["observation"], dtype=np.float64)]
        ).astype(np.float32)

    def d4rl_goal(self) -> np.ndarray:
        return self._to_d4rl_xy(self.goal)

    def d4rl_reset_xy(self) -> np.ndarray:
        return self._to_d4rl_xy(self.reset_pos)
