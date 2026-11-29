from __future__ import annotations

import numpy as np
import torch

from models.stage73 import TD3BCAgent


def test_td3bc_update_shapes():
    torch.manual_seed(0)
    agent = TD3BCAgent(3, 1, np.array([-2.0]), np.array([2.0]), hidden=16, device="cpu")
    batch = {
        "obs": torch.randn(8, 3),
        "actions": torch.rand(8, 1) * 4 - 2,
        "rewards": torch.randn(8),
        "next_obs": torch.randn(8, 3),
        "terminals": torch.zeros(8),
    }
    info = agent.update(batch)
    assert {"critic", "actor", "bc", "q"} <= set(info)
    action = agent.act(np.zeros(3, dtype=np.float32))
    assert action.shape == (1,)
    assert -2.0 <= float(action[0]) <= 2.0
