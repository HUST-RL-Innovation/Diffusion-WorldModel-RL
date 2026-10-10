"""Construct fake Toy fixtures for Stage5 I/O/integration testing ONLY.

The random SAC teacher and random diffusion model DO NOT represent learned RL
policies. Their outputs must never be compared as research performance results.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from envs import make_env_from_config
from envs.wrapper import collect_transitions
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac import SACAgent
from utils.dataset import save_transition_batch
from utils import load_config


def prepare():
    torch.set_num_threads(1);torch.manual_seed(42)
    cfg=load_config(ROOT/'configs/stage5_toy_smoke.yaml')
    env=make_env_from_config(cfg['env'],seed=15)
    try:
        for name,eps,seed in [('train',8,100),('val',4,200),('test',3,300)]:
            data=collect_transitions(env,num_episodes=eps,policy='random',seed=seed)
            save_transition_batch(ROOT/cfg['data'][name],data)
    finally: env.close()
    checkpoint=ROOT/cfg['sac']['checkpoint'];checkpoint.parent.mkdir(parents=True,exist_ok=True)
    teacher=SACAgent(3,1,[-1],[1],hidden_dim=16)
    torch.save({**teacher.checkpoint_state(), 'obs_dim':3, 'action_dim':1,
        'action_low':np.array([-1],np.float32),'action_high':np.array([1],np.float32),
        'hidden_dim':16,'config':{'model':{'hidden_dim':16},'training':{}}},checkpoint)
    den=ConditionalMLPDenoiser(1,3,hidden_dim=16,time_dim=8)
    policy=GaussianDiffusionPolicy(den,1,num_steps=3,action_low=[-1],action_high=[1])
    bc=ROOT/cfg['diffusion']['initial_checkpoint'];bc.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'policy_state_dict':policy.state_dict(),'condition_type':'obs',
                'condition_dim':3,'obs_dim':3,'action_dim':1},bc)
    print('[smoke] Created synthetic Toy dataset and RANDOM, untrained checkpoints.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    prepare()
    if not args.prepare_only:
        from subprocess import run
        run([sys.executable,str(ROOT/'scripts/stage5_run.py'),
             '--config','configs/stage5_toy_smoke.yaml','--device','cpu'],cwd=ROOT,check=True)
        print('[smoke] Pass: I/O pipeline only. No learned performance claim.')

if __name__=='__main__': main()
