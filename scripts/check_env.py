from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import infer_env_spec, make_env, reset_env, step_env_full


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Pendulum-v1")
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = make_env(args.env, horizon=args.horizon, seed=args.seed)
    try:
        spec = infer_env_spec(env)
        obs = reset_env(env, seed=args.seed)
        action = (spec.action_low + spec.action_high) / 2.0
        next_obs, reward, terminated, truncated, _ = step_env_full(env, action)
        print(f"env: {args.env}")
        print(f"obs_dim: {spec.obs_dim}, action_dim: {spec.action_dim}")
        print(f"action_low: {spec.action_low.tolist()}")
        print(f"action_high: {spec.action_high.tolist()}")
        print(f"reset obs: {np.array2string(obs, precision=4)}")
        print(f"one-step next_obs: {np.array2string(next_obs, precision=4)}")
        print(
            f"reward: {reward:.4f}, terminated={terminated}, truncated={truncated}"
        )
        print("environment smoke test passed")
    finally:
        if hasattr(env, "close"):
            env.close()


if __name__ == "__main__":
    main()
