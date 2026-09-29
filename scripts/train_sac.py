from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import infer_env_spec, make_env_from_config, random_policy, reset_env, step_env_full
from models.sac import SACAgent
from utils import ExperimentLogger, ReplayBuffer, load_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_agent(
    agent: SACAgent,
    env_config: dict,
    episodes: int,
    seed: int,
) -> tuple[float, float]:
    env = make_env_from_config(env_config, seed=seed)
    returns: list[float] = []
    try:
        for episode in range(episodes):
            obs = reset_env(env, seed=seed + episode)
            episode_done = False
            episode_return = 0.0
            while not episode_done:
                action = agent.act(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = step_env_full(env, action)
                episode_done = bool(terminated or truncated)
                episode_return += reward
            returns.append(episode_return)
    finally:
        if hasattr(env, "close"):
            env.close()

    values = np.asarray(returns, dtype=np.float64)
    return float(values.mean()), float(values.std())


def save_checkpoint(
    agent: SACAgent,
    config: dict,
    path: Path,
    step: int,
    eval_return: float | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **agent.checkpoint_state(),
        "config": config,
        "obs_dim": agent.obs_dim,
        "action_dim": agent.action_dim,
        "hidden_dim": agent.hidden_dim,
        "action_low": agent.actor.action_low.detach().cpu().numpy(),
        "action_high": agent.actor.action_high.detach().cpu().numpy(),
        "step": int(step),
        "eval_return": None if eval_return is None else float(eval_return),
    }
    torch.save(payload, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "sac_pendulum.yaml"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 0))
    set_seed(seed)
    device = torch.device(args.device)

    env_cfg = config["env"]
    env = make_env_from_config(env_cfg, seed=seed)
    spec = infer_env_spec(env)

    model_cfg = config.get("model", {})
    train_cfg = config["training"]
    replay_cfg = config.get("replay", {})

    agent = SACAgent(
        obs_dim=spec.obs_dim,
        action_dim=spec.action_dim,
        action_low=spec.action_low,
        action_high=spec.action_high,
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        gamma=float(train_cfg.get("gamma", 0.99)),
        tau=float(train_cfg.get("tau", 0.005)),
        actor_lr=float(train_cfg.get("actor_lr", 3e-4)),
        critic_lr=float(train_cfg.get("critic_lr", 3e-4)),
        alpha_lr=float(train_cfg.get("alpha_lr", 3e-4)),
        init_alpha=float(train_cfg.get("init_alpha", 0.2)),
        autotune_alpha=bool(train_cfg.get("autotune_alpha", True)),
        target_entropy=train_cfg.get("target_entropy"),
        device=device,
    )
    replay = ReplayBuffer(
        obs_dim=spec.obs_dim,
        action_dim=spec.action_dim,
        capacity=int(replay_cfg.get("capacity", 100000)),
        seed=seed,
    )

    total_steps = int(args.steps or train_cfg.get("total_steps", 50000))
    start_steps = int(train_cfg.get("start_steps", 2000))
    update_after = int(train_cfg.get("update_after", 1000))
    update_every = max(1, int(train_cfg.get("update_every", 1)))
    updates_per_step = max(1, int(train_cfg.get("updates_per_step", 1)))
    batch_size = int(train_cfg.get("batch_size", 256))
    log_every = max(1, int(train_cfg.get("log_every", 1000)))
    eval_every = max(1, int(train_cfg.get("eval_every", 5000)))
    eval_episodes = int(train_cfg.get("eval_episodes", 10))

    checkpoint_dir = ROOT / str(train_cfg.get("checkpoint_dir", "checkpoints"))
    best_path = checkpoint_dir / str(train_cfg.get("checkpoint_name", "sac_pendulum.pt"))
    last_path = checkpoint_dir / str(
        train_cfg.get("last_checkpoint_name", "sac_pendulum_last.pt")
    )
    logger = ExperimentLogger(ROOT / "runs", "sac")

    print(
        f"SAC env={env_cfg.get('id')} obs_dim={spec.obs_dim} action_dim={spec.action_dim} "
        f"action_low={spec.action_low.tolist()} action_high={spec.action_high.tolist()} "
        f"device={device} total_steps={total_steps}"
    )

    obs = reset_env(env, seed=seed)
    episode_return = 0.0
    episode_length = 0
    episode_index = 0
    best_eval_return = -float("inf")
    rng = np.random.default_rng(seed)
    latest_update_metrics: dict[str, float] = {}

    try:
        for step in range(1, total_steps + 1):
            if step <= start_steps:
                action = random_policy(spec.action_low, spec.action_high, rng)
            else:
                action = agent.act(obs, deterministic=False)

            next_obs, reward, terminated, truncated, _ = step_env_full(env, action)
            episode_done = bool(terminated or truncated)
            # Important: time-limit truncation is not treated as an MDP terminal.
            replay.add(obs, action, reward, next_obs, terminal=terminated)

            obs = next_obs
            episode_return += reward
            episode_length += 1

            if (
                step >= update_after
                and len(replay) >= batch_size
                and step % update_every == 0
            ):
                for _ in range(updates_per_step):
                    latest_update_metrics = agent.update(replay.sample(batch_size, device))

            if episode_done:
                episode_index += 1
                logger.log(
                    step,
                    {
                        "episode_return": episode_return,
                        "episode_length": float(episode_length),
                        "episode_index": float(episode_index),
                    },
                )
                obs = reset_env(env, seed=seed + episode_index)
                episode_return = 0.0
                episode_length = 0

            if step == 1 or step % log_every == 0:
                metrics = {
                    "replay_size": float(len(replay)),
                    **latest_update_metrics,
                }
                logger.log(step, metrics)

            if step % eval_every == 0 or step == total_steps:
                mean_return, std_return = evaluate_agent(
                    agent,
                    env_cfg,
                    episodes=eval_episodes,
                    seed=seed + 10000,
                )
                logger.log(
                    step,
                    {
                        "eval_return_mean": mean_return,
                        "eval_return_std": std_return,
                    },
                )
                print(
                    f"evaluation step={step}: return={mean_return:.3f} +/- {std_return:.3f}"
                )
                if mean_return > best_eval_return:
                    best_eval_return = mean_return
                    save_checkpoint(agent, config, best_path, step, mean_return)
                    print(f"Saved new best SAC checkpoint: {best_path}")

        save_checkpoint(agent, config, last_path, total_steps, None)
        print(f"Training finished. Best evaluation return: {best_eval_return:.3f}")
        print(f"Best checkpoint: {best_path}")
        print(f"Last checkpoint: {last_path}")
    finally:
        if hasattr(env, "close"):
            env.close()


if __name__ == "__main__":
    main()
