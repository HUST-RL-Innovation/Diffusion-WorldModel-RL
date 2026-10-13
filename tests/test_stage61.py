"""Stage6.1 functional/regression tests without requiring Gymnasium (toy env)."""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from envs.wrapper import TransitionBatch
from models.sac.agent import SACAgent
from models.stage5 import ResidualWorldModelEnsemble
from models.stage61.core import validate, build_hybrid_from_checkpoint, conservative_sac_step
from scripts.stage5_train_diffusion import build_policy
from scripts.stage61_train import train
from scripts.stage61_eval import evaluate
from utils.dataset import save_transition_batch


def setup(root,variant='conservative_full'):
    path=ROOT/f'configs/stage61_{variant}_s43.yaml'
    cfg=yaml.safe_load(path.read_text())
    cfg['env']={'id':'toy','horizon':6}
    cfg['output_dir']=f'runs/stage61/{variant}/test'
    cfg['data']={'train':'data/train.npz','val':'data/val.npz'}
    cfg['sac']['checkpoint']='checkpoints/src/sac.pt'
    cfg['world_model']['checkpoint']='checkpoints/src/world.pt'
    cfg['diffusion']['checkpoint']='checkpoints/src/diff.pt'
    cfg['diffusion']['steps']=2;cfg['diffusion']['hidden_dim']=16;cfg['diffusion']['time_dim']=8
    cfg['planner']['candidates']=2;cfg['planner']['horizon']=2
    cfg['stage61']['online_steps']=12
    cfg['stage61']['offline_updates']=2
    cfg['stage61']['min_online_before_update']=1
    cfg['stage61']['eval_every']=6
    cfg['stage61']['dev_episodes']=2
    cfg['stage61']['batch_size']=8
    cfg['stage61']['online_buffer_capacity']=32
    cfg['stage61']['sac_update_interval']=2
    cfg['stage61']['diffusion_update_interval']=2
    cfg['stage61']['world_update_interval']=4
    cfg['stage61']['world_updates_per_interval']=1
    cfg['stage61']['outputs']={k:f'checkpoints/stage61/{variant}/test/{k}.pt'
                               for k in ('sac','world_model','diffusion','warm_diffusion')}
    cfg['world_model']['max_val_next_obs_mse']=1e6
    cfg['world_model']['max_val_reward_mse']=1e6
    rng=np.random.default_rng(22)
    obs=rng.normal(size=(64,3)).astype('float32')
    actions=rng.uniform(-1.,1.,size=(64,1)).astype('float32')
    nobs=0.96*obs
    rews=-np.square(obs).sum(axis=1).astype('float32')
    zeros=np.zeros(64,dtype='float32')
    batch=TransitionBatch(obs,actions,rews,nobs,zeros,terminals=zeros)
    save_transition_batch(root/cfg['data']['train'],batch)
    save_transition_batch(root/cfg['data']['val'],batch)
    torch.manual_seed(42)
    sac=SACAgent(3,1,[-1.],[1.],hidden_dim=16,device='cpu')
    source={'obs_dim':3,'action_dim':1,
            'action_low':np.asarray([-1.],dtype='float32'),
            'action_high':np.asarray([1.],dtype='float32'),
            'hidden_dim':16,
            'config':{'training':{'gamma':.99},'model':{'hidden_dim':16}},
            **sac.checkpoint_state()}
    path=root/cfg['sac']['checkpoint'];path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(source,path)
    world=ResidualWorldModelEnsemble(3,1,members=2,hidden_dim=16)
    world.fit_statistics(torch.from_numpy(obs),torch.from_numpy(actions),
                         torch.from_numpy(nobs),torch.from_numpy(rews))
    path=root/cfg['world_model']['checkpoint'];path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(world.payload(1,{'next_obs_mse':1.,'reward_mse':1.}),path)
    diff=build_policy(cfg,(3,1,np.array([-1.]),np.array([1.])),torch.device('cpu'))
    path=root/cfg['diffusion']['checkpoint'];path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'policy_state_dict':diff.state_dict(),'config':cfg,
                'condition_type':'obs','action_dim':1,'condition_dim':3},path)
    return cfg


def test_seed_overlap_fails(tmp_path):
    cfg=setup(tmp_path)
    cfg['stage61']['dev_seed']=80000
    with pytest.raises(ValueError,match='overlap'):
        validate(cfg)


def test_safe_outputs_not_reused(tmp_path):
    cfg=setup(tmp_path)
    cfg['stage61']['outputs']['sac']=cfg['sac']['checkpoint']
    with pytest.raises(ValueError,match='overwrites'):
        validate(cfg)


def test_hybrid_update_low_learning_rates_and_frozen_teacher(tmp_path):
    cfg=setup(tmp_path)
    from models.sac.checkpoint import build_sac_agent_from_checkpoint
    sac,ckpt=build_sac_agent_from_checkpoint(tmp_path/cfg['sac']['checkpoint'])
    hy=build_hybrid_from_checkpoint(sac,ckpt,cfg['stage61'],torch.device('cpu'))
    assert hy.actor_optimizer.param_groups[0]['lr']==cfg['stage61']['sac_actor_lr']
    b={'obs':torch.zeros(8,3),'actions':torch.zeros(8,1),
       'rewards':torch.zeros(8),'next_obs':torch.zeros(8,3),'terminals':torch.zeros(8)}
    before=sac.actor.state_dict()['trunk.0.weight'].clone() if 'trunk.0.weight' in sac.actor.state_dict() else list(sac.actor.parameters())[0].detach().clone()
    info=conservative_sac_step(hy,sac,b,cfg['stage61'])
    assert np.isfinite(info['q_data_mean'])
    after=sac.actor.state_dict()['trunk.0.weight'] if 'trunk.0.weight' in sac.actor.state_dict() else list(sac.actor.parameters())[0]
    assert torch.equal(before,after)


@pytest.mark.parametrize('variant',['frozen','diffusion_only','world_diffusion','conservative_full'])
def test_online_ablation_end_to_end(tmp_path,variant):
    cfg=setup(tmp_path,variant)
    run=train(cfg,root=tmp_path,device='cpu')
    summary=json.loads((run/'summary.json').read_text())
    assert summary['new_environment_interactions']==12
    assert summary['offline_warmstart_updates']==2
    rows=list(csv.DictReader((run/'updates.csv').open()))
    assert any(r['phase']=='offline_warmstart' for r in rows)
    if variant=='frozen': assert not any(r['phase']=='online' for r in rows)
    else: assert any(r['phase']=='online' and int(r['online_count'])>0 for r in rows)
    assert len(list(csv.DictReader((run/'dev_metrics.csv').open())))==3
    assert (run/'snapshots/step_0000000/diffusion.pt').exists()
    evaluate(cfg,root=tmp_path,device='cpu',episodes=2)
    assert (run/'evaluation/evaluation_summary.json').exists()
    with pytest.raises(FileExistsError): train(cfg,root=tmp_path,device='cpu')


def test_frozen_collection_same_interaction_trajectory(tmp_path):
    """Identical fixed collection policy + common seeds produce matched real data."""
    c0=setup(tmp_path,'frozen')
    c1=setup(tmp_path,'diffusion_only')
    r0=train(c0,root=tmp_path,device='cpu')
    r1=train(c1,root=tmp_path,device='cpu')
    with (r0/'episodes.csv').open() as f: x=list(csv.DictReader(f))
    with (r1/'episodes.csv').open() as f: y=list(csv.DictReader(f))
    assert [z['return'] for z in x]==[z['return'] for z in y]
