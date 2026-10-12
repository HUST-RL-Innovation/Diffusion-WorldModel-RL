"""Stage5.1 follow-up: backward compatibility, isolation, snapshot probe smoke."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac import SACAgent
from models.stage5 import ResidualWorldModelEnsemble
from models.stage5.policy import diffusion_rl_loss
from scripts import stage51_supp_config as config_mod
from scripts import stage51_supp_train as train_mod
from scripts import stage51_supp_probe as probe_mod
from scripts.stage51_supp_config import EVAL_SEED, SEEDS, VARIANTS, PARAMS, build
from scripts.stage51_gradient_probe import diagnostic_batch

@pytest.fixture(autouse=True)
def setup_rng():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)


def components():
    pol=GaussianDiffusionPolicy(ConditionalMLPDenoiser(1,3,time_dim=8,hidden_dim=16),
                                1,num_steps=3,action_low=[-2],action_high=[2])
    world=ResidualWorldModelEnsemble(3,1,members=2,hidden_dim=16)
    teacher=SACAgent(3,1,[-2],[2],hidden_dim=16)
    for net in (world,teacher):
        net.eval()
        for p in net.parameters():p.requires_grad_(False)
    obs=torch.randn(10,3);a=torch.randn(10,1)
    return pol,world,teacher,obs,a


def test_bootstrap_default_exact_compatibility_and_zero_branch():
    pol,world,teacher,obs,a=components()
    torch.manual_seed(123)
    ref,stats_ref=diffusion_rl_loss(pol,obs,a,world,teacher)
    torch.manual_seed(123)
    new,stats_new=diffusion_rl_loss(pol,obs,a,world,teacher,bootstrap_weight=1.0)
    assert torch.equal(ref,new)
    assert stats_ref==stats_new
    torch.manual_seed(123)
    model_only,stats=diffusion_rl_loss(pol,obs,a,world,teacher,bootstrap_weight=0.0)
    assert torch.isfinite(model_only) and stats['q_loss'] != 0
    assert stats['imagined_loss'] != stats_ref['imagined_loss']
    with pytest.raises(ValueError):
        diffusion_rl_loss(pol,obs,a,world,teacher,bootstrap_weight=-0.01)
    with pytest.raises(ValueError):
        diffusion_rl_loss(pol,obs,a,world,teacher,bootstrap_weight=1.01)


def test_gradient_probe_uses_actual_bootstrap_loss():
    pol,world,teacher,obs,a=components()
    kw=dict(imagination_horizon=2,bc_weight=1.0,q_weight=.25,
            imagined_weight=.1,anchor_weight=.5,uncertainty_weight=1.0)
    torch.manual_seed(998)
    full=diagnostic_batch(pol,obs,a,world,teacher,{**kw,'bootstrap_weight':1.0},.99)
    torch.manual_seed(998)
    part=diagnostic_batch(pol,obs,a,world,teacher,{**kw,'bootstrap_weight':0.0},.99)
    assert full['grad_norm_weighted_imagine'] == pytest.approx(.1*full['grad_norm_full_imagine'])
    assert part['grad_norm_weighted_imagine'] == pytest.approx(.1*part['grad_norm_model_only'])
    assert part['grad_cos_q_imagine'] == pytest.approx(part['grad_cos_q_model_only'])
    assert full['grad_cos_q_imagine'] == pytest.approx(full['grad_cos_q_full_imagine'])


def test_all_configs_disjoint_and_preserve_teacher():
    seen=set()
    for variant in VARIANTS:
        for seed in SEEDS:
            cfg=build(variant,seed)
            assert cfg['seed']==seed
            assert cfg['diffusion']['training']['imagined_weight']==PARAMS[variant][0]
            assert cfg['diffusion']['training']['bootstrap_weight']==PARAMS[variant][1]
            assert cfg['diffusion']['initial_checkpoint']=='checkpoints/diffusion_pendulum.pt'
            assert cfg['sac']['checkpoint']=='checkpoints/hybrid/offline_stable_offline.pt'
            assert cfg['evaluation']['seed']==EVAL_SEED
            assert cfg['diffusion']['checkpoint'].startswith('checkpoints/stage51_supplement/')
            assert cfg['output_dir'].startswith('runs/stage51_supplement/')
            assert cfg['diffusion']['checkpoint'] not in seen
            seen.add(cfg['diffusion']['checkpoint'])
    assert len(seen)==9


def test_smoke_training_snapshots_probe_and_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod,'ROOT',tmp_path)
    monkeypatch.setattr(train_mod,'ROOT',tmp_path)
    monkeypatch.setattr(probe_mod,'ROOT',tmp_path)
    # Registered Stage5.1 source config in temporary test repository.
    source=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/stage51_full_s43.yaml').read_text())
    source_file=tmp_path/'configs/stage51_full_s43.yaml'
    source_file.parent.mkdir(parents=True)
    source_file.write_text(yaml.safe_dump(source))
    for variant in ('full_retrain','no_terminal_q'):
        cfg=config_mod.build(variant,43)
        config_path=config_mod.name(variant,43)
        config_path.write_text(yaml.safe_dump(cfg))
    # Tiny synthetic dataset. The test checks mechanics, not Pendulum accuracy.
    for split in ('train','val'):
        p=tmp_path/'data/pendulum'/f'{split}.npz'
        p.parent.mkdir(parents=True,exist_ok=True)
        rng=np.random.default_rng(333)
        obs=rng.normal(size=(32,3)).astype('float32')
        act=np.clip(rng.normal(size=(32,1)),-2,2).astype('float32')
        np.savez_compressed(p,obs=obs,actions=act,rewards=np.zeros(32,dtype='float32'),
                            next_obs=obs.copy(),dones=np.zeros(32,dtype='float32'))
    torch.manual_seed(33)
    teacher=SACAgent(3,1,[-2],[2],hidden_dim=16)
    teacher_path=tmp_path/'checkpoints/hybrid/offline_stable_offline.pt'
    teacher_path.parent.mkdir(parents=True)
    torch.save({**teacher.checkpoint_state(),'obs_dim':3,'action_dim':1,
                'action_low':np.array([-2],dtype='float32'),
                'action_high':np.array([2],dtype='float32'),'hidden_dim':16,
                'config':{}},teacher_path)
    den=ConditionalMLPDenoiser(1,3,hidden_dim=256,time_dim=64)
    pol=GaussianDiffusionPolicy(den,1,num_steps=16,action_low=[-2],action_high=[2])
    init_path=tmp_path/'checkpoints/diffusion_pendulum.pt'
    torch.save({'policy_state_dict':pol.state_dict(),'condition_type':'obs',
                'action_dim':1,'condition_dim':3},init_path)
    world=ResidualWorldModelEnsemble(3,1,members=2,hidden_dim=16)
    for variant in ('full_retrain','no_terminal_q'):
        world_path=tmp_path/'checkpoints/stage5/replicas/43/world_ensemble.pt'
        world_path.parent.mkdir(parents=True,exist_ok=True)
        if not world_path.exists():torch.save(world.payload(),world_path)
        result=train_mod.train_one(config_mod.name(variant,43),device='cpu',smoke_steps=2)
        assert result.is_file()
        snaps=result.parent/'snapshots'
        assert {p.name for p in snaps.iterdir()}=={'step00000.pt','step00001.pt','step00002.pt'}
        with pytest.raises(FileExistsError):
            train_mod.train_one(config_mod.name(variant,43),device='cpu',smoke_steps=2)
        out=probe_mod.run(config_mod.name(variant,43),device='cpu',
                          batches=1,batch_size=8,smoke=True)
        assert (out/'gradient_trajectory.csv').is_file()
        with (out/'gradient_trajectory.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==3 and [int(r['step']) for r in rows]==[0,1,2]
        assert all(float(r['grad_norm_weighted_imagine'])>=0 for r in rows)
        with pytest.raises(FileExistsError):
            probe_mod.run(config_mod.name(variant,43),device='cpu',
                          batches=1,batch_size=8,smoke=True)
    assert not (tmp_path/'checkpoints/stage51_supplement/full_retrain').exists()
    assert not (tmp_path/'runs/stage51_supplement/full_retrain').exists()


def test_analysis_with_synthetic_complete_matrix(tmp_path):
    from scripts.stage51_supp_aggregate import analyze
    from scripts.stage51_supp_config import SNAPSHOTS
    # 9 model trajectories, 9 disjoint holdouts of 100 episodes.
    for v in VARIANTS:
        for seed in SEEDS:
            gp=tmp_path/'gradient_probes'/v/f's{seed}'
            gp.mkdir(parents=True)
            rows=[]
            for step in SNAPSHOTS:
                rows.append(dict(step=step,grad_norm_weighted_bc=2.0,
                        grad_norm_weighted_q=.03,grad_norm_weighted_imagine=.01,
                        grad_norm_weighted_anchor=.3,grad_norm_total_weighted=2.2,
                        grad_cos_q_imagine=.7,grad_cos_q_model_only=-.4,
                        imagine_over_bc=.005,q_over_bc=.015,clip_fraction=.03))
            with (gp/'gradient_trajectory.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            ep=tmp_path/v/f's{seed}'/'holdout_eval'
            ep.mkdir(parents=True)
            with (ep/'evaluation_provenance.json').open('w') as f:
                json.dump(dict(variant=v,seed=seed,
                     environment_seed_start=70000,episodes=100),f)
            with (ep/'evaluation_episodes.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['policy','reset_seed','return']);writer.writeheader()
                for policy in ('diffusion_rl_ddpm','wm_diffusion_rl'):
                    for k in range(100):
                        writer.writerow({'policy':policy,'reset_seed':70000+k,
                                         'return':-250+seed-43+k*.1+10*(v=='no_terminal_q')})
    gr,means,eps,summary,paired=analyze(tmp_path,with_eval=True)
    assert len(gr)==9*len(SNAPSHOTS)
    assert len(means)==3*len(SNAPSHOTS)
    assert len(eps)==18 and len(paired)==12
    relevant=[r for r in summary if r['variant']=='no_terminal_q_minus_full_retrain']
    assert len(relevant)==2
    assert all(r['mean_return']==pytest.approx(10) for r in relevant)
