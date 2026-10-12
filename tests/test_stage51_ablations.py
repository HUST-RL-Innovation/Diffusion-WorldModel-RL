"""Stage5.1 loss-gating and output-isolation regressions."""
from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac import SACAgent
from models.stage5 import ResidualWorldModelEnsemble
import models.stage5.policy as objective
from scripts.stage51_make_configs import VARIANTS, SEEDS, WEIGHTS, build_config
from scripts.stage51_run import select_task, require_inputs


@pytest.fixture(autouse=True)
def set_seed():
    torch.set_num_threads(1)
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)


def parts():
    obs, action = torch.randn(6, 3), torch.randn(6, 1).clamp(-2, 2)
    world = ResidualWorldModelEnsemble(3, 1, members=2, hidden_dim=16)
    teacher = SACAgent(3, 1, [-2.0], [2.0], hidden_dim=16)
    diffuser = GaussianDiffusionPolicy(
        ConditionalMLPDenoiser(1, 3, time_dim=8, hidden_dim=16),
        action_dim=1, num_steps=3, action_low=[-2.0], action_high=[2.0])
    for network in (world, teacher):
        for p in network.parameters():
            p.requires_grad_(False)
    return diffuser, obs, action, world, teacher


def test_neither_does_not_use_q_or_imagined(monkeypatch):
    policy, obs, data_action, world, teacher = parts()

    def forbidden(*unused_args, **unused_kwargs):
        raise AssertionError('disabled Q / imagination branch was evaluated')

    monkeypatch.setattr(teacher.q1, 'forward', forbidden)
    monkeypatch.setattr(teacher.q2, 'forward', forbidden)
    monkeypatch.setattr(objective, 'imagined_value', forbidden)
    loss, metrics = objective.diffusion_rl_loss(
        policy, obs, data_action, world, teacher, q_weight=0, imagined_weight=0)
    assert float(metrics['q_loss']) == 0
    assert float(metrics['imagined_loss']) == 0
    assert float(metrics['model_disagreement']) == 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())


def test_no_imagine_skips_world_differentiation(monkeypatch):
    policy, obs, actions, world, teacher = parts()

    def fail(*unused_args, **unused_kwargs):
        raise AssertionError('No-Imagine must not compute imagined rollout')

    monkeypatch.setattr(objective, 'imagined_value', fail)
    loss, metrics = objective.diffusion_rl_loss(
        policy, obs, actions, world, teacher, q_weight=0.25, imagined_weight=0)
    assert metrics['imagined_loss'] == 0
    assert np.isfinite(metrics['q_loss'])
    loss.backward()


def test_no_q_skips_direct_q_loss(monkeypatch):
    policy, obs, actions, world, teacher = parts()
    # Imagined loss contains its OWN terminal Q bootstrap; "No-Q" only removes
    # the direct q_weight term. This dummy rollout isolates and tests that term.
    def fake_imagine(o, a, w, c, **unused_kw):
        return a.square().mean(dim=-1), a.new_zeros(a.shape[0])

    monkeypatch.setattr(objective, 'imagined_value', fake_imagine)
    loss, metrics = objective.diffusion_rl_loss(
        policy, obs, actions, world, teacher, q_weight=0, imagined_weight=0.1)
    assert metrics['q_loss'] == 0 and metrics['q_mean'] == 0
    assert np.isfinite(metrics['imagined_loss'])
    loss.backward()


def test_full_uses_all_terms():
    policy, obs, actions, world, teacher = parts()
    loss, info = objective.diffusion_rl_loss(policy, obs, actions, world, teacher)
    loss.backward()
    assert torch.isfinite(loss)
    assert info['q_mean'] != 0
    assert any(p.grad is not None for p in policy.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in world.parameters())


def test_config_matrix_is_isolated_and_aligned():
    assert len(VARIANTS) * len(SEEDS) == 12
    for variant in VARIANTS:
        for seed in SEEDS:
            cfg = build_config(variant, seed)
            train = cfg['diffusion']['training']
            assert (train['q_weight'], train['imagined_weight']) == WEIGHTS[variant]
            assert cfg['seed'] == seed
            assert cfg['evaluation']['seed'] == 60000
            assert cfg['evaluation']['episodes'] == 100
            assert cfg['planner']['trust_radius'] == 1.0
            assert cfg['diffusion']['initial_checkpoint'] == 'checkpoints/diffusion_pendulum.pt'
            assert cfg['world_model']['checkpoint'].endswith(f'{seed}/world_ensemble.pt')
            assert cfg['output_dir'] == f'runs/stage51/{variant}/s{seed}'
            if variant == 'full':
                assert cfg['diffusion']['checkpoint'] == f'checkpoints/stage5/replicas/{seed}/diffusion_rl.pt'
            else:
                assert cfg['diffusion']['checkpoint'].startswith('checkpoints/stage51/')
    assert select_task('train', 0) == ('no_q', 43)
    assert select_task('train', 8) == ('neither', 45)
    assert select_task('eval', 0) == ('full', 43)
    assert select_task('eval', 11) == ('neither', 45)
    with pytest.raises(ValueError):
        select_task('train', 9)
