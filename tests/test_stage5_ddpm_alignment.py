"""Tests that Stage5 DDPM optimization samples exactly what Stage3 executes."""
import torch
import pytest
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.stage5 import differentiable_ddpm


def policy_fixture():
    torch.manual_seed(23)
    model = GaussianDiffusionPolicy(
        ConditionalMLPDenoiser(1, 3, hidden_dim=32, time_dim=16),
        action_dim=1, num_steps=16, action_low=[-2.0], action_high=[2.0]
    )
    return model, torch.randn(8, 3)


def test_reparameterized_ddpm_matches_existing_stage3_sampler_on_same_noise_stream():
    model, obs = policy_fixture()
    torch.manual_seed(4242)
    old = model.sample(obs)
    torch.manual_seed(4242)
    new = differentiable_ddpm(model, obs)
    torch.testing.assert_close(old, new, rtol=1e-6, atol=1e-6)
    assert bool(((new >= -2.) & (new <= 2.)).all())


def test_ddpm_chain_propagates_gradients_to_denoiser():
    model, obs = policy_fixture()
    torch.manual_seed(5151)
    out = differentiable_ddpm(model, obs)
    (out.square().mean()).backward()
    norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert norm > 0.0


def test_ddpm_rejects_misshapen_initial_noise():
    model, obs = policy_fixture()
    with pytest.raises(ValueError, match='initial_noise'):
        differentiable_ddpm(model, obs, initial_noise=torch.randn(4, 1))
