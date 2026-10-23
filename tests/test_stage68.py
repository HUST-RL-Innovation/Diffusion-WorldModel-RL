from __future__ import annotations

import torch

from models.stage68 import LatentActorCritic, lambda_returns


def test_lambda_returns_terminal_value():
    rewards = torch.tensor([[1.0, 1.0]])
    values = torch.tensor([[0.0, 0.0, 10.0]])
    returns = lambda_returns(rewards, values, gamma=0.5, lam=1.0)
    assert returns.shape == (1, 2)
    # R_1 = 1 + 0.5 * 10 = 6; R_0 = 1 + 0.5 * 6 = 4
    assert torch.allclose(returns, torch.tensor([[4.0, 6.0]]))


def test_actor_action_bounds_and_logprob():
    actor = LatentActorCritic(8, 1, hidden=16, action_low=(-2.0,), action_high=(2.0,))
    z = torch.randn(5, 8)
    action, log_prob = actor.act(z, deterministic=True)
    assert action.shape == (5, 1)
    assert torch.all(action >= -2.0) and torch.all(action <= 2.0)
    assert log_prob.shape == (5,)
