from __future__ import annotations
import numpy as np
import pytest
import torch
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner, differentiable_ddim, diffusion_rl_loss
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac import SACAgent

@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)
    torch.manual_seed(17)


def components(obs_dim=3, action_dim=1, members=3, timesteps=3):
    model = ResidualWorldModelEnsemble(obs_dim, action_dim, members=members, hidden_dim=16)
    x = torch.randn(64, obs_dim)
    a = torch.rand(64, action_dim) * 4 - 2
    no = x + torch.randn_like(x)*0.1
    r = -(a.square().sum(dim=-1))
    model.fit_statistics(x,a,no,r)
    sac = SACAgent(obs_dim, action_dim, [-2.0], [2.0], hidden_dim=16)
    diffuser = GaussianDiffusionPolicy(
        ConditionalMLPDenoiser(action_dim,obs_dim,time_dim=8,hidden_dim=16),
        action_dim, num_steps=timesteps, action_low=[-2.0], action_high=[2.0])
    for p in model.parameters(): p.requires_grad_(False)
    for p in sac.parameters(): p.requires_grad_(False)
    return model, sac, diffuser, x, a, no, r


def test_bootstrapped_world_model_and_finite_disagreement():
    m, _, _, obs, act, no, r=components()
    idx=torch.randint(0,64,(m.members,12))
    loss=m.bootstrap_loss(obs,act,no,r,idx)
    assert torch.isfinite(loss)
    assert not loss.requires_grad  # frozen model: no backward is expected
    nxt, rew, unc=m.predict(obs[:4], act[:4])
    assert nxt.shape==(4,3) and rew.shape==(4,) and unc.shape==(4,)
    assert torch.isfinite(unc).all() and (unc>=0).all()


def test_world_training_gradient():
    model,*tail=components()
    for p in model.parameters(): p.requires_grad_(True)
    _, _, _, obs, act, no, rew=components()
    model.fit_statistics(obs,act,no,rew)
    loss=model.bootstrap_loss(obs,act,no,rew,torch.randint(0,64,(model.members,16)))
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_ddim_action_bounds_and_policy_gradients():
    _,_,policy,obs,*_=components()
    a=differentiable_ddim(policy,obs[:8])
    assert a.shape==(8,1) and torch.all(a>=-2) and torch.all(a<=2)
    a.mean().backward()
    assert sum(float(p.grad.abs().sum()) for p in policy.parameters() if p.grad is not None)>0


def test_diffusion_rl_trains_actor_but_not_teacher_or_world():
    model,sac,policy,obs,act,*_=components()
    loss,metrics=diffusion_rl_loss(policy,obs[:8],act[:8],model,sac,horizon=2)
    loss.backward()
    assert torch.isfinite(loss)
    assert 'imagined_return' in metrics and 'model_disagreement' in metrics
    assert any(p.grad is not None for p in policy.parameters())
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in sac.parameters())


def test_planning_proposals_and_selection_shapes():
    model,sac,policy,obs,*_=components()
    for source in ['sac','diffusion']:
        plan=WorldModelPlanner(model,sac,policy,candidates=4,horizon=2,source=source)
        actions,diagnostics=plan.select(obs[:2])
        assert actions.shape==(2,1) and actions.abs().max()<=2.0
        assert np.isfinite(diagnostics['predicted_score'])
        assert np.isfinite(diagnostics['uncertainty'])


def test_invalid_horizon_rejected():
    from models.stage5 import imagined_value
    model,sac,policy,obs,act,*_=components()
    with pytest.raises(ValueError):
        imagined_value(obs[:4],act[:4],model,sac,.99,horizon=20)
