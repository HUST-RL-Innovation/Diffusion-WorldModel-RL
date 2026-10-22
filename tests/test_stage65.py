"""Contract tests for the Stage6.5 latent RSSM."""
from __future__ import annotations

import torch

from models.stage65 import LatentRSSM


def _model() -> LatentRSSM:
    model = LatentRSSM(3, 1, deter_dim=16, latent_dim=4, hidden_dim=16)
    obs = torch.randn(8, 3) * 0.2
    act = torch.randn(8, 1)
    rew = torch.randn(8)
    model.fit_statistics(obs, act, rew)
    return model


def test_sequence_loss_and_backward() -> None:
    model = _model()
    obs = torch.randn(2, 6, 3) * 0.2
    act = torch.randn(2, 6, 1)
    rew = torch.randn(2, 6)
    loss, info = model.sequence_loss(obs, act, rew, beta=0.1, free_bits=0.01)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_prior_rollout_shapes() -> None:
    model = _model()
    model.eval()
    obs0 = torch.randn(2, 3) * 0.2
    actions = torch.randn(2, 5, 1)
    obs, reward = model.rollout_prior(obs0, actions)
    assert obs.shape == (2, 5, 3)
    assert reward.shape == (2, 5)


def test_encode_sequence_shape() -> None:
    model = _model()
    model.eval()
    obs = torch.randn(2, 6, 3) * 0.2
    act = torch.randn(2, 6, 1)
    z = model.encode_sequence(obs, act)
    assert z.shape == (2, 6, 4)
