"""Stage5.1 gradient probe: do not change training or existing checkpoints."""
import random

import numpy as np
import pytest
import torch

from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac import SACAgent
from models.stage5 import ResidualWorldModelEnsemble
from models.stage5.policy import differentiable_ddpm
from scripts.stage51_gradient_probe import (sample_with_clip_trace, diagnostic_batch,
                                             grad_cosine, grad_norm)


@pytest.fixture
def tiny():
    torch.set_num_threads(1)
    random.seed(55)
    np.random.seed(55)
    torch.manual_seed(55)
    policy = GaussianDiffusionPolicy(
        ConditionalMLPDenoiser(1, 3, time_dim=8, hidden_dim=16),
        1, num_steps=3, action_low=[-2.0], action_high=[2.0])
    world = ResidualWorldModelEnsemble(3, 1, members=2, hidden_dim=16)
    teacher = SACAgent(3, 1, [-2.0], [2.0], hidden_dim=16)
    for model in (world, teacher):
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
    obs = torch.randn(8, 3)
    act = torch.randn(8, 1).clamp(-2, 2)
    config = dict(imagination_horizon=2, bc_weight=1.0, q_weight=0.25,
                  imagined_weight=0.1, anchor_weight=0.5, uncertainty_weight=1.0)
    return policy, world, teacher, obs, act, config


def test_clip_sampler_matches_stage5_distribution_and_rng(tiny):
    policy, _, _, obs, _, _ = tiny
    torch.manual_seed(9901)
    reference = differentiable_ddpm(policy, obs)
    torch.manual_seed(9901)
    actual, raw = sample_with_clip_trace(policy, obs)
    assert torch.allclose(reference, actual, atol=1e-6, rtol=1e-6)
    assert raw.shape == (obs.shape[0], 1)
    assert (actual.abs() <= 2.0).all()


def test_gradient_cosine_math():
    x = (torch.tensor([1., 0.]),)
    y = (torch.tensor([0., 1.]),)
    assert grad_norm(x) == pytest.approx(1.0)
    assert grad_cosine(x, y) == pytest.approx(0.0)
    assert grad_cosine(x, x) == pytest.approx(1.0)
    assert grad_cosine(x, (torch.zeros(2),)) is None


def test_probe_does_not_update_any_parameters(tiny):
    policy, world, teacher, obs, act, cfg = tiny
    before = [x.detach().clone() for x in policy.parameters()]
    result = diagnostic_batch(policy, obs, act, world, teacher, cfg, gamma=0.99)
    assert all(torch.equal(x, y) for x, y in zip(before, policy.parameters()))
    assert all(p.grad is None for p in policy.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in world.parameters())
    assert 0.0 <= result['clip_fraction'] <= 1.0
    assert -1.0 <= result['grad_cos_q_imagine'] <= 1.0
    assert result['grad_norm_bc'] > 0
    assert result['grad_norm_q'] > 0
    assert result['grad_norm_imagine'] >= 0
    assert result['grad_norm_model_only'] >= 0


def test_zero_weight_still_reports_counterfactual_gradients(tiny):
    policy, world, teacher, obs, act, cfg = tiny
    cfg['q_weight'] = 0.0
    cfg['imagined_weight'] = 0.0
    result = diagnostic_batch(policy, obs, act, world, teacher, cfg, gamma=0.99)
    assert result['grad_norm_weighted_q'] == 0.0
    assert result['grad_norm_weighted_imagine'] == 0.0
    assert result['grad_norm_q'] > 0.0
    assert result['grad_norm_imagine'] >= 0.0
    assert result['grad_norm_total_weighted'] > 0.0
