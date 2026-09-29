from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import make_env_from_config, reset_env, step_env_full
from models.sac import build_sac_agent_from_checkpoint
from utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "sac_pendulum.yaml"))
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "sac_pendulum.pt"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    env = make_env_from_config(config["env"], seed=args.seed)
    agent, payload = build_sac_agent_from_checkpoint(
        args.checkpoint, device=args.device, load_critics=False
    )

    returns: list[float] = []
    lengths: list[int] = []
    try:
        for episode in range(args.episodes):
            obs = reset_env(env, seed=args.seed + episode)
            episode_done = False
            episode_return = 0.0
            length = 0
            while not episode_done:
                action = agent.act(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = step_env_full(env, action)
                episode_done = bool(terminated or truncated)
                episode_return += reward
                length += 1
            returns.append(episode_return)
            lengths.append(length)
            print(f"episode {episode + 1:02d}: return={episode_return:.3f}, steps={length}")
    finally:
        if hasattr(env, "close"):
            env.close()

    values = np.asarray(returns, dtype=np.float64)
    print(
        f"SAC deterministic return: {values.mean():.3f} +/- {values.std():.3f} "
        f"over {len(values)} episodes; checkpoint_step={payload.get('step')}"
    )

    run_dir = ROOT / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "sac_evaluation.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "seed", "return", "length"])
        for episode, (episode_return, length) in enumerate(zip(returns, lengths)):
            writer.writerow([episode, args.seed + episode, episode_return, length])
    print(f"Saved episode returns: {path}")


if __name__ == "__main__":
    main()
