from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import collect_transitions, infer_env_spec, make_env_from_config
from models.sac import build_sac_agent_from_checkpoint
from utils import load_config, save_transition_batch, split_by_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "dataset_config.yaml"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 0))
    env_cfg = config["env"]
    env_id = str(env_cfg.get("id", "toy"))
    env = make_env_from_config(env_cfg, seed=seed)
    spec = infer_env_spec(env)

    data_cfg = config["data"]
    policy_name = str(data_cfg.get("policy", "heuristic"))
    policy = policy_name

    if policy_name == "sac":
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        checkpoint = ROOT / str(data_cfg.get("checkpoint", "checkpoints/sac_pendulum.pt"))
        agent, _ = build_sac_agent_from_checkpoint(
            checkpoint, device=args.device, load_critics=False
        )
        deterministic = bool(data_cfg.get("deterministic", False))
        noise_std = float(data_cfg.get("action_noise_std", 0.0))
        rng = np.random.default_rng(seed + 12345)

        def sac_policy(obs: np.ndarray) -> np.ndarray:
            action = agent.act(obs, deterministic=deterministic)
            if noise_std > 0.0:
                action = action + rng.normal(0.0, noise_std, size=action.shape).astype(
                    np.float32
                )
            return np.clip(action, spec.action_low, spec.action_high).astype(np.float32)

        policy = sac_policy

    try:
        data = collect_transitions(
            env,
            num_episodes=int(data_cfg.get("num_episodes", 100)),
            policy=policy,
            noise_scale=float(data_cfg.get("noise_scale", 0.25)),
            seed=seed,
            env_id=env_id,
        )
    finally:
        if hasattr(env, "close"):
            env.close()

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
        terminals = int(split_data.terminals.sum()) if split_data.terminals is not None else -1
        timeouts = int(split_data.timeouts.sum()) if split_data.timeouts is not None else -1
        print(
            f"{name:>5}: transitions={len(split_data):6d}, episodes={episodes:3d}, "
            f"terminals={terminals:3d}, timeouts={timeouts:3d}, "
            f"obs={split_data.obs.shape}, actions={split_data.actions.shape}"
        )

    print(
        f"Saved fixed offline dataset to: {output_dir} | env={env_id} | policy={policy_name}"
    )
    describe("train", train)
    describe("val", val)
    describe("test", test)


if __name__ == "__main__":
    main()
