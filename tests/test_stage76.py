from __future__ import annotations

import numpy as np
import torch

from models.stage76 import IQLAgent


def test_iql_update_and_action():
    torch.manual_seed(0)
    agent = IQLAgent(3, 1, np.array([-2.0]), np.array([2.0]), hidden=16, device="cpu")
    batch = {"obs": torch.randn(8, 3), "actions": torch.rand(8, 1) * 4 - 2,
             "rewards": torch.randn(8), "next_obs": torch.randn(8, 3), "terminals": torch.zeros(8)}
    info = agent.update(batch)
    assert {"q", "v", "actor", "adv"} <= set(info)
    a = agent.act(np.zeros(3, dtype=np.float32))
    assert a.shape == (1,) and -2.0 <= float(a[0]) <= 2.0
