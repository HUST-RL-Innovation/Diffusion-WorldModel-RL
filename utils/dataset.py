from __future__ import annotations

from pathlib import Path

import numpy as np

from envs.wrapper import TransitionBatch


def save_transition_batch(path: str | Path, data: TransitionBatch) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "obs": data.obs.astype(np.float32),
        "actions": data.actions.astype(np.float32),
        "rewards": data.rewards.astype(np.float32),
        "next_obs": data.next_obs.astype(np.float32),
        "dones": data.dones.astype(np.float32),
    }
    if data.episode_ids is not None:
        payload["episode_ids"] = data.episode_ids.astype(np.int64)
    if data.terminals is not None:
        payload["terminals"] = data.terminals.astype(np.float32)
    if data.timeouts is not None:
        payload["timeouts"] = data.timeouts.astype(np.float32)
    np.savez_compressed(path, **payload)


def load_transition_batch(path: str | Path) -> TransitionBatch:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run scripts/collect_dataset.py first."
        )

    with np.load(path) as data:
        episode_ids = data["episode_ids"].astype(np.int64) if "episode_ids" in data else None
        terminals = data["terminals"].astype(np.float32) if "terminals" in data else None
        timeouts = data["timeouts"].astype(np.float32) if "timeouts" in data else None
        return TransitionBatch(
            obs=data["obs"].astype(np.float32),
            actions=data["actions"].astype(np.float32),
            rewards=data["rewards"].astype(np.float32),
            next_obs=data["next_obs"].astype(np.float32),
            dones=data["dones"].astype(np.float32),
            episode_ids=episode_ids,
            terminals=terminals,
            timeouts=timeouts,
        )


def _subset(data: TransitionBatch, mask: np.ndarray) -> TransitionBatch:
    return TransitionBatch(
        obs=data.obs[mask],
        actions=data.actions[mask],
        rewards=data.rewards[mask],
        next_obs=data.next_obs[mask],
        dones=data.dones[mask],
        episode_ids=data.episode_ids[mask] if data.episode_ids is not None else None,
        terminals=data.terminals[mask] if data.terminals is not None else None,
        timeouts=data.timeouts[mask] if data.timeouts is not None else None,
    )


def split_by_episode(
    data: TransitionBatch,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 0,
) -> tuple[TransitionBatch, TransitionBatch, TransitionBatch]:
    """Split complete episodes, preventing transition leakage across splits."""

    if data.episode_ids is None:
        raise ValueError("episode_ids are required for trajectory-level splitting.")
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0):
        raise ValueError("Invalid train_ratio/val_ratio.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0.")

    episodes = np.unique(data.episode_ids)
    if len(episodes) < 3:
        raise ValueError("At least 3 episodes are required for train/val/test splitting.")

    rng = np.random.default_rng(seed)
    shuffled = episodes.copy()
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    if n_train + n_val >= n_total:
        n_val = max(1, n_total - n_train - 1)
    n_test = n_total - n_train - n_val
    if n_test < 1:
        n_train = max(1, n_train - 1)
        n_test = n_total - n_train - n_val

    train_eps = shuffled[:n_train]
    val_eps = shuffled[n_train : n_train + n_val]
    test_eps = shuffled[n_train + n_val :]

    train = _subset(data, np.isin(data.episode_ids, train_eps))
    val = _subset(data, np.isin(data.episode_ids, val_eps))
    test = _subset(data, np.isin(data.episode_ids, test_eps))
    return train, val, test


def sample_batch(
    data: TransitionBatch,
    batch_size: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    indices = rng.integers(0, len(data), size=batch_size)
    batch = {
        "obs": data.obs[indices],
        "actions": data.actions[indices],
        "rewards": data.rewards[indices],
        "next_obs": data.next_obs[indices],
        "dones": data.dones[indices],
    }
    if data.terminals is not None:
        batch["terminals"] = data.terminals[indices]
    if data.timeouts is not None:
        batch["timeouts"] = data.timeouts[indices]
    return batch
