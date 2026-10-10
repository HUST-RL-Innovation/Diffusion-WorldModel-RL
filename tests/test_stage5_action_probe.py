import torch
from scripts.stage5_probe_ranker import exact_pendulum_step

def test_equilibrium_zero_action():
    obs = torch.tensor([[1.,0.,0.]])
    new, reward = exact_pendulum_step(obs, torch.zeros(1,1))
    assert torch.allclose(new, obs, atol=1e-7)
    assert torch.allclose(reward, torch.tensor([0.]))

def test_equilibrium_torque_and_clipping():
    obs = torch.tensor([[1.,0.,0.]])
    next1, rew1 = exact_pendulum_step(obs, torch.tensor([[2.]]))
    next2, rew2 = exact_pendulum_step(obs, torch.tensor([[200.]]))
    assert torch.allclose(next1,next2)
    assert torch.allclose(rew1,rew2)
    assert abs(next1[0,2].item() - 0.3) < 1e-6
    assert abs(rew1.item() + 0.004) < 1e-6

def test_action_reward_symmetry_upright():
    obs = torch.tensor([[1.,0.,0.],[1.,0.,0.]])
    nxt,r=exact_pendulum_step(obs, torch.tensor([[2.],[-2.]]))
    assert abs(float(r[0]-r[1])) < 1e-6
    assert abs(float(nxt[0,2]+nxt[1,2])) < 1e-6


def test_diagnostic_full_scores_equal_planner_imagined_values():
    import numpy as np
    from types import SimpleNamespace
    from models.sac.agent import SACAgent
    from models.stage5.ensemble import ResidualWorldModelEnsemble
    from models.stage5.policy import imagined_value
    from scripts.stage5_probe_ranker import inspect_candidates
    torch.manual_seed(19)
    teacher = SACAgent(3,1,np.array([-2.]),np.array([2.]),hidden_dim=16)
    world = ResidualWorldModelEnsemble(3,1,members=2,hidden_dim=16,pendulum_projection=True)
    env = SimpleNamespace(unwrapped=SimpleNamespace(g=10.,m=1.,l=1.,dt=.05,max_speed=8.,max_torque=2.))
    obs = torch.tensor([[1.,0.,0.]])
    cand = torch.tensor([[-1.],[-.2],[.3],[1.]])
    with torch.no_grad():
        scores = inspect_candidates(world,teacher,obs,cand,horizon=2,gamma=.99,uncertainty_weight=1.,env=env)
        st = obs.repeat(4,1)
        full, _=imagined_value(st,cand,world,teacher,.99,2,1.,bootstrap_weight=1.)
        reward_only, _=imagined_value(st,cand,world,teacher,.99,2,0.,bootstrap_weight=0.)
    assert torch.allclose(scores['world_full'], full, atol=1e-6)
    assert torch.allclose(scores['reward_only'], reward_only, atol=1e-6)
