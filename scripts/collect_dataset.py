from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import collect_transitions, make_env
from utils import load_config, save_transition_batch, split_by_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "dataset_config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 0))
    env_cfg = config["env"]

    env = make_env(
        env_cfg.get("id", "toy"),
        horizon=int(env_cfg.get("horizon", 80)),
        target=float(env_cfg.get("target", 1.0)),
        action_limit=float(env_cfg.get("action_limit", 1.0)),
        process_noise=float(env_cfg.get("process_noise", 0.005)),
        seed=seed,
    )

    data_cfg = config["data"]
    data = collect_transitions(
        env,
        num_episodes=int(data_cfg.get("num_episodes", 100)),
        policy=data_cfg.get("policy", "heuristic"),
        noise_scale=float(data_cfg.get("noise_scale", 0.25)),
        seed=seed,
    )

    split_cfg = config["split"]
    train, val, test = split_by_episode(
        data,
        train_ratio=float(split_cfg.get("train_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        seed=seed,
    )

    output_dir = ROOT / str(data_cfg.get("output_dir", "data/toy"))
    save_transition_batch(output_dir / "train.npz", train)
    save_transition_batch(output_dir / "val.npz", val)
    save_transition_batch(output_dir / "test.npz", test)

    def describe(name, split_data) -> None:
        episodes = (
            len(np.unique(split_data.episode_ids))
            if split_data.episode_ids is not None
            else -1
        )
        print(
            f"{name:>5}: transitions={len(split_data):5d}, episodes={episodes:3d}, "
            f"obs={split_data.obs.shape}, actions={split_data.actions.shape}"
        )

    print(f"Saved fixed offline dataset to: {output_dir}")
    describe("train", train)
    describe("val", val)
    describe("test", test)


if __name__ == "__main__":
    main()
