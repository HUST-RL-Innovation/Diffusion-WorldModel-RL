"""Stage6 functional tests + tiny end-to-end online learning on toy environment."""
from __future__ import annotations
import copy
import hashlib
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from models.stage6 import validate_stage6_config, world_update, policy_update
from models.sac.agent import SACAgent
from models.stage5 import ResidualWorldModelEnsemble
from scripts.stage5_train_diffusion import build_policy
from scripts.stage6_train import train
from scripts.stage6_eval import evaluate
from envs.wrapper import TransitionBatch
from utils.dataset import save_transition_batch
from utils.hybrid_replay import ReplayBank, MixedReplay


def make_cfg():
    return {
        'seed':43,'torch_threads':1,'env':{'id':'toy','horizon':6},
        'data':{'train':'data/train.npz','val':'data/val.npz'},
        'sac':{'checkpoint':'checkpoints/source/sac.pt','online_checkpoint':'checkpoints/stage6/sac.pt','gamma':.99},
        'world_model':{'checkpoint':'checkpoints/source/world.pt','online_checkpoint':'checkpoints/stage6/world.pt',
                       'max_val_next_obs_mse':10000, 'max_val_reward_mse':10000},
        'diffusion':{'initial_checkpoint':'checkpoints/source/bc.pt',
                     'checkpoint':'checkpoints/source/diffusion.pt',
                     'online_checkpoint':'checkpoints/stage6/diffusion.pt',
                     'steps':2,'hidden_dim':16,'time_dim':8,
                     'training':{'bc_weight':1.0,'q_weight':0.25,'imagined_weight':0.1,
                                 'anchor_weight':0.5,'uncertainty_weight':0.01,
                                 'imagination_horizon':2,'clip_grad':5.0}},
        'planner':{'candidates':2,'horizon':2,'score_mode':'world_full','trust_radius':1.,'uncertainty_weight':1.},
        'evaluation':{'episodes':2,'seed':80000},'output_dir':'runs/stage6/test',
        'stage6':{'offline_updates':2,'online_steps':12,'batch_size':8,
                  'online_buffer_capacity':32,'min_online_before_update':1,
                  'sac_updates_per_step':1,'diffusion_updates_per_step':1,
                  'world_update_interval':4,'world_updates_per_interval':1,
                  'snapshot_every':6,'offline_fraction':0.5,'offline_fraction_world':0.5,
                  'policy_lr':1e-4,'world_lr':1e-4, 'collection_policy':'diffusion'}
    }


def init_files(root, cfg):
    np.random.seed(42);torch.manual_seed(42)
    d=root/'data'; d.mkdir(parents=True)
    obs=np.random.normal(size=(64,3)).astype('float32')
    actions=np.random.uniform(-1,1,size=(64,1)).astype('float32')
    next_obs=obs*0.95
    rewards=(-np.sum(obs**2,axis=1)).astype('float32')
    zeros=np.zeros(64,dtype='float32')
    data=TransitionBatch(obs,actions,rewards,next_obs,zeros,terminals=zeros)
    save_transition_batch(root/cfg['data']['train'],data)
    save_transition_batch(root/cfg['data']['val'],data)
    sac=SACAgent(3,1,[-1.],[1.],hidden_dim=16,device='cpu')
    sac_ckpt={'obs_dim':3,'action_dim':1,'action_low':np.asarray([-1.],dtype='float32'),
              'action_high':np.asarray([1.],dtype='float32'),'hidden_dim':16,
              'config':{'training':{'gamma':.99},'model':{'hidden_dim':16}},**sac.checkpoint_state()}
    p=root/cfg['sac']['checkpoint']; p.parent.mkdir(parents=True,exist_ok=True);torch.save(sac_ckpt,p)
    world=ResidualWorldModelEnsemble(3,1,members=2,hidden_dim=16)
    world.fit_statistics(torch.as_tensor(obs),torch.as_tensor(actions),
                         torch.as_tensor(next_obs),torch.as_tensor(rewards))
    p=root/cfg['world_model']['checkpoint'];p.parent.mkdir(parents=True,exist_ok=True)
    torch.save(world.payload(1,{'next_obs_mse':1.,'reward_mse':1.}),p)
    policy=build_policy(cfg, (3,1,np.asarray([-1.]),np.asarray([1.])),torch.device('cpu'))
    p=root/cfg['diffusion']['checkpoint'];p.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'policy_state_dict':policy.state_dict(),'config':cfg,
                'condition_type':'obs','action_dim':1,'condition_dim':3},p)


def test_config_rejects_bad_mix():
    cfg=make_cfg();cfg['stage6']['offline_fraction']=-0.1
    with pytest.raises(ValueError):validate_stage6_config(cfg)


def test_replay_mixed_real_new_data():
    cfg=make_cfg(); d=TransitionBatch(np.zeros((4,3),dtype='float32'),
              np.zeros((4,1),dtype='float32'),np.zeros(4,dtype='float32'),
              np.zeros((4,3),dtype='float32'),np.zeros(4,dtype='float32'),
              terminals=np.zeros(4,dtype='float32'))
    offline=ReplayBank.from_dataset(d,42);online=ReplayBank(3,1,16,99)
    online.add([1,1,1],[.5],1.,[2,2,2],False)
    batch,counts=MixedReplay(offline,online,0).sample(8,0.5,torch.device('cpu'))
    assert counts.offline==4 and counts.online==4
    assert (batch['obs'].sum(dim=-1)>0).sum()==4


def test_timeout_bootstraps_and_sac_update(tmp_path):
    cfg=make_cfg();init_files(tmp_path,cfg)
    result=train(cfg,root=tmp_path,device='cpu')
    assert result.exists()
    import json,csv
    s=json.loads((result/'summary.json').read_text())
    assert s['new_environment_interactions']==12
    assert s['online_buffer_transitions']==12
    assert s['complete_online_episodes']>=1
    rows=list(csv.DictReader((result/'updates.csv').open()))
    assert len(rows)>12
    assert any(int(r['online_count'])>0 for r in rows if r['phase']=='online')
    assert any(r['phase']=='world' for r in rows)
    assert (result/'snapshots/envstep_0000006.pt').exists()
    assert (tmp_path/'checkpoints/stage6/diffusion.pt').exists()
    assert (tmp_path/'checkpoints/stage6/world.pt').exists()
    assert (tmp_path/'checkpoints/stage6/sac.pt').exists()
    evaluate(cfg,root=tmp_path,device='cpu',episodes=2)
    assert (result/'evaluation/evaluation_summary.json').exists()
    with pytest.raises(FileExistsError):train(cfg,root=tmp_path)
    with pytest.raises(FileExistsError):evaluate(cfg,root=tmp_path,episodes=2)


def test_offline_phase_only_is_supported(tmp_path):
    cfg=make_cfg();cfg['output_dir']='runs/offlineonly';cfg['stage6']['online_steps']=0
    init_files(tmp_path,cfg)
    train(cfg,root=tmp_path,device='cpu')
    import json
    summary=json.loads((tmp_path/'runs/offlineonly/summary.json').read_text())
    assert summary['new_environment_interactions']==0
    assert summary['offline_updates']==2
