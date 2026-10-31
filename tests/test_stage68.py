from __future__ import annotations

import torch

from models.stage68 import LatentActorCritic, imagine_rollout, lambda_returns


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


class _DummyWorld:
    def imagine_step(self, h, z, action):
        return h, z, None, None, torch.zeros(h.shape[0], device=h.device)


def test_reinforce_critic_has_gradient():
    torch.manual_seed(0)
    actor = LatentActorCritic(7, 1, hidden=16, action_low=(-2.0,), action_high=(2.0,))
    h = torch.zeros(4, 4)
    z = torch.zeros(4, 3)
    actor_loss, critic_loss, _ = imagine_rollout(_DummyWorld(), actor, h, z, horizon=3, mode="reinforce")
    assert actor_loss.requires_grad
    assert critic_loss.requires_grad
    (actor_loss + critic_loss).backward()
    assert any(p.grad is not None for p in actor.critic.parameters())
