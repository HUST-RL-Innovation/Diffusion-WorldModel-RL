"""Fixed offline replay, online ring buffer, and reproducible mixed batches."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from envs.wrapper import TransitionBatch


FIELDS = ("obs", "actions", "rewards", "next_obs", "terminals")


class ReplayBank:
    """Replay that samples with replacement even when fewer than batch_size exist."""
    def __init__(self, obs_dim: int, action_dim: int, capacity: int, seed: int):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.terminals = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    @classmethod
    def from_dataset(cls, data: TransitionBatch, seed: int, *,
                     require_terminals: bool = True):
        if len(data) < 1:
            raise ValueError("Offline dataset must not be empty")
        if data.terminals is None and require_terminals:
            raise ValueError("Dataset lacks 'terminals'. Do not use dones in place of true terminals: timeouts must bootstrap.")
        bank = cls(data.obs.shape[1], data.actions.shape[1], len(data), seed)
        bank.obs[:] = data.obs
        bank.actions[:] = data.actions
        bank.rewards[:] = data.rewards
        bank.next_obs[:] = data.next_obs
        bank.terminals[:] = data.terminals if data.terminals is not None else data.dones
        bank.size = len(data)
        return bank

    def add(self, obs, action, reward, next_obs, terminal):
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminals[i] = float(terminal)
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample_numpy(self, batch_size: int) -> dict[str, np.ndarray]:
        if self.size == 0:
            raise ValueError("Cannot sample an empty replay")
        ids = self.rng.integers(0, self.size, size=batch_size)
        return {key: getattr(self, key)[ids].copy() for key in FIELDS}


@dataclass
class MixCounts:
    offline: int
    online: int


class MixedReplay:
    def __init__(self, offline: ReplayBank | None, online: ReplayBank | None,
                 seed: int = 0):
        self.offline = offline
        self.online = online
        self.rng = np.random.default_rng(seed)

    def sample(self, batch_size: int, offline_fraction: float,
               device: torch.device) -> tuple[dict[str, torch.Tensor], MixCounts]:
        if not 0 <= offline_fraction <= 1:
            raise ValueError("offline_fraction must be within [0,1]")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        n_off = int(round(offline_fraction * batch_size))
        n_on = batch_size - n_off
        if n_on and (self.online is None or len(self.online) == 0):
            n_off, n_on = batch_size, 0
        if n_off and (self.offline is None or len(self.offline) == 0):
            n_on, n_off = batch_size, 0
        if n_off == 0 and n_on == 0:
            raise ValueError("No replay data available")
        sources = []
        if n_off:
            sources.append(self.offline.sample_numpy(n_off))
        if n_on:
            sources.append(self.online.sample_numpy(n_on))
        permutation = self.rng.permutation(batch_size)
        batch = {}
        for key in FIELDS:
            values = np.concatenate([source[key] for source in sources], axis=0)
            batch[key] = torch.as_tensor(values[permutation], device=device, dtype=torch.float32)
        return batch, MixCounts(offline=n_off, online=n_on)
