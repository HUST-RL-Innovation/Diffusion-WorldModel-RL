"""Short-horizon replay check: feed D4RL dataset actions through the adapter's
D4RL Ant dynamics and compare the resulting 29-D observations to the dataset.

The Ant is chaotic: tiny MuJoCo version/contact differences amplify over long
horizons, so we report first-step and short-horizon errors, not full-episode
agreement.  This checks action scaling, timestep, observation layout and the
coordinate-frame translation used by `antmaze_d4rl_env`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from antmaze_d4rl_env import D4RLAntMazeEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cases = [("umaze", "umaze", 3505), ("medium_diverse", "medium-diverse", 0)]
    report = {}
    for task, raw_name, start in cases:
        env = D4RLAntMazeEnv(task)
        raw = a.root / "data/d4rl_raw" / f"antmaze-{raw_name}-v2.hdf5"
        with h5py.File(raw, "r") as h:
            obs = h["observations"][:]
            act = h["actions"][:]
            term = h["terminals"][:]
        first = np.flatnonzero(term[start:] > 0.5)
        steps = int(first[0] + 1) if len(first) else 50
        env.reset(seed=0)
        shift = env.obs_shift
        qpos = np.r_[obs[start, :2] - shift, obs[start, 2:15]].astype(np.float64)
        qvel = obs[start, 15:29].astype(np.float64)
        env.ant_env.set_state(qpos, qvel)
        rows = []
        for i in range(steps):
            ob, _, _, _, _ = env.ant_env.step(act[start + i].astype(np.float64))
            d4 = ob.copy()
            d4[:2] += shift
            ref = obs[start + i + 1]
            rows.append({
                "step": i + 1,
                "max_abs": float(np.abs(d4 - ref).max()),
                "mean_abs": float(np.abs(d4 - ref).mean()),
                "xy_dist": float(np.linalg.norm(d4[:2] - ref[:2])),
            })
        env.close()
        report[task] = {
            "start_index": start, "steps": steps,
            "first_step_max_abs": rows[0]["max_abs"],
            "first_step_xy_dist": rows[0]["xy_dist"],
            "first10_mean_max_abs": float(np.mean([r["max_abs"] for r in rows[:10]])),
            "first10_mean_xy_dist": float(np.mean([r["xy_dist"] for r in rows[:10]])),
            "first50_mean_xy_dist": float(np.mean([r["xy_dist"] for r in rows[:50]])),
            "long_horizon_note": "chaotic divergence expected after short horizon",
        }
        print(task, json.dumps(report[task], indent=2))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
