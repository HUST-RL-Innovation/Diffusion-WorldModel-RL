"""Stage6.2 independent tests (no real GPU/checkpoints required)."""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch
from pathlib import Path

from models.stage62.core import (action_gradients, auc_higher_risk, finite_difference,
                                 gradient_agreement)
from models.stage62.pendulum_oracle import PendulumOracle
from models.sac.agent import SACAgent
from models.stage5.ensemble import ResidualWorldModelEnsemble


class FakePendulum:
    """Small deterministic 3D-observation Gymnasium-style substitute for tests."""
    def __init__(self):
        self.unwrapped=self
        self.state=np.array([0.2,0.1],dtype=np.float64)
        self.n=0
    def _get_obs(self):
        return np.asarray([math.cos(self.state[0]),math.sin(self.state[0]),self.state[1]],dtype=np.float32)
    def reset(self,seed=None):
        self.state=np.array([0.2,0.1],dtype=np.float64);self.n=0
        return self._get_obs(),{}
    def step(self, action):
        a=float(np.asarray(action).reshape(-1)[0])
        angle,vel=self.state
        vel=np.clip(.95*vel+.1*a+.05*math.sin(angle),-8,8)
        angle=angle+.05*vel
        self.state=np.array([angle,vel]);self.n+=1
        r=-angle**2-.05*vel**2-.01*a*a
        return self._get_obs(),float(r),False,self.n>=200,{}
    def close(self):pass


def make_teacher():
    teacher=SACAgent(3,1,np.array([-2.]),np.array([2.]),hidden_dim=16,device='cpu')
    teacher.eval()
    for p in teacher.parameters():p.requires_grad_(False)
    return teacher


def make_world():
    model=ResidualWorldModelEnsemble(3,1,members=2,hidden_dim=16,pendulum_projection=True)
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    return model


def test_bound_aware_finite_difference():
    # Analytic function f(a)= a[0]^2 + 3*a[1].
    result=finite_difference(lambda a:float(a[0]**2+3*a[1]),[0.2,0.9],
                step=.01,low=[-1.,-1.],high=[1.,1.])
    np.testing.assert_allclose(result,[.4,3.0],atol=1e-4)
    close_to_bound=finite_difference(lambda a:float(a[0]**2),[1.0],step=.02,low=[-1],high=[1])
    assert .95<close_to_bound[0]<1.99
    with pytest.raises(ValueError):finite_difference(lambda a:1.,[0.],step=0.,low=[-1],high=[1])


def test_auc_handles_ties_and_one_class():
    assert auc_higher_risk([0,1,2,3],[0,0,1,1])==1.0
    assert auc_higher_risk([1,1],[0,1])==0.5
    assert math.isnan(auc_higher_risk([1,2],[0,0]))


def test_sign_threshold():
    flag,n=gradient_agreement([-1,1],[.001,2],minimum_magnitude=.05)
    assert (flag,n)==(1.,1)
    flag,n=gradient_agreement([-1],[.001],minimum_magnitude=.05)
    assert n==0 and math.isnan(flag)


def test_world_action_autograd():
    torch.manual_seed(42)
    world=make_world();teacher=make_teacher()
    state=np.array([1.0,0.,0.],dtype=np.float32)
    score,grad=action_gradients(world,teacher,state,[0.25],horizon=2,device='cpu')
    assert 'model_full' in score and 'uncertainty' in score
    for x in grad.values():
        assert x.shape==(1,) and np.isfinite(x).all()
    # Predict model score derivative matches independent central difference.
    from models.stage62.core import world_scores
    def model_val(a):
        with torch.no_grad():
            s=torch.tensor(state).reshape(1,-1)
            act=torch.as_tensor(a,dtype=torch.float32).reshape(1,-1)
            return float(world_scores(world,teacher,s,act,horizon=2)['model_full'][0])
    numeric=finite_difference(model_val,[.25],step=.001,low=[-2],high=[2])
    np.testing.assert_allclose(numeric,grad['model_full'],rtol=0.1,atol=.02)
    assert all(p.grad is None for p in world.parameters())
    assert all(p.grad is None for p in teacher.parameters())


def test_oracle_state_clone(monkeypatch):
    import models.stage62.pendulum_oracle as oracle_module
    monkeypatch.setattr(oracle_module,'make_env_from_config', lambda *_args,**_kw:FakePendulum())
    with_teacher=make_teacher()
    oracle=PendulumOracle({'id':'Pendulum-v1'},with_teacher,seed=100)
    state=np.array([math.cos(.4),math.sin(.4),.3],dtype=np.float32)
    assert oracle.rollout(state,[1.],3,bootstrap=False)==oracle.rollout(state,[1.],3,bootstrap=False)
    assert np.isfinite(oracle.rollout(state,[1.],3,bootstrap=True))
    clone=oracle.restore(state)
    np.testing.assert_allclose(clone,state,atol=1e-6)
    oracle.close()


def test_unsupported_env():
    with pytest.raises(ValueError,match='Pendulum-v1'):
        PendulumOracle({'id':'Reacher-v5'},make_teacher())


def test_validate_config():
    from scripts.stage62_probe import validate
    cfg={'env':{'id':'Pendulum-v1','horizon':200},'output_dir':'runs/stage62/diagnostic_s43',
         'stage62':{'horizon':2,'long_horizon':50,'num_states':10,'candidates':4,
                    'finite_difference_step':.05,'gradient_step':.1,'sign_threshold':.05,
                    'gain_tolerance':.01,'uncertainty_weight':1.,'action_source':'teacher',
                    'trust_radius':1.},'sac':{'checkpoint':'old.pt'},'world_model':{'checkpoint':'old2.pt'}}
    validate(cfg)
    cfg['env']['id']='Reacher-v5'
    with pytest.raises(ValueError):validate(cfg)


def test_end_to_end_synthetic_checkpoints(monkeypatch, tmp_path):
    """Exercise real file loading, score/FD probes, output write and collision guards."""
    import scripts.stage62_probe as probe_mod
    import models.stage62.pendulum_oracle as oracle_mod
    from models.diffusion import ConditionalMLPDenoiser,GaussianDiffusionPolicy
    monkeypatch.setattr(probe_mod,'ROOT',tmp_path)
    monkeypatch.setattr(oracle_mod,'make_env_from_config',lambda *_a,**_kw:FakePendulum())
    torch.manual_seed(17)
    teacher=make_teacher();world=make_world()
    paths=['checkpoints/sac.pt','checkpoints/world.pt','checkpoints/diffusion.pt','data/val.npz']
    for path in paths:(tmp_path/path).parent.mkdir(parents=True,exist_ok=True)
    torch.save({**teacher.checkpoint_state(),'obs_dim':3,'action_dim':1,'hidden_dim':16,
                'action_low':np.array([-2.],dtype=np.float32),'action_high':np.array([2.],dtype=np.float32),
                'config':{'training':{'gamma':.99}}},tmp_path/paths[0])
    torch.save(world.payload(),tmp_path/paths[1])
    config={'diffusion':{'hidden_dim':16,'time_dim':16,'steps':3}}
    policy=GaussianDiffusionPolicy(ConditionalMLPDenoiser(1,3,hidden_dim=16,time_dim=16),
                                    1,num_steps=3,action_low=[-2],action_high=[2])
    torch.save({'config':config,'policy_state_dict':policy.state_dict(),
                'condition_type':'obs','condition_dim':3,'action_dim':1},tmp_path/paths[2])
    angles=np.arange(10)*.07
    obs=np.stack([np.cos(angles),np.sin(angles),np.zeros(10)],axis=1).astype(np.float32)
    np.savez_compressed(tmp_path/paths[3],obs=obs,actions=np.zeros((10,1),dtype=np.float32),
             rewards=np.zeros(10,dtype=np.float32),next_obs=obs.copy(),dones=np.zeros(10,dtype=np.float32))
    cfg={'seed':43,'torch_threads':1,'env':{'id':'Pendulum-v1','horizon':200},
         'data':{'val':paths[3]},'sac':{'checkpoint':paths[0],'gamma':.99},
         'world_model':{'checkpoint':paths[1]},'diffusion':{'checkpoint':paths[2]},
         'output_dir':'runs/stage62/diagnostic_s43',
         'stage62':{'num_states':4,'action_source':'teacher_and_diffusion','candidates':3,
                    'horizon':2,'long_horizon':10,'finite_difference_step':.08,
                    'gradient_step':.15,'sign_threshold':.05,'gain_tolerance':.01,
                    'uncertainty_weight':1.,'trust_radius':1.}}
    result=probe_mod.probe(cfg,device='cpu',smoke=True)
    assert result['gradient_probes']==8
    assert result['candidate_sets']==8
    folder=tmp_path/'runs/stage62/smoke/s43'
    assert (folder/'gradient_probes.csv').is_file()
    assert (folder/'candidate_ranking.csv').is_file()
    assert (folder/'summary.json').is_file()
    assert (folder/'metadata.json').is_file()
    with pytest.raises(FileExistsError):probe_mod.probe(cfg,device='cpu',smoke=True)
