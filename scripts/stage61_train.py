"""Stage6.1: conservative offline-to-online ablations with immutable Stage6 outputs.

Four variants: frozen, diffusion_only, world_diffusion, conservative_full.
Training episodes and development evaluation never use the final 80000+ seeds.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from envs import make_env_from_config, reset_env, step_env_full, infer_env_spec
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble
from models.stage61.core import (validate, build_hybrid_from_checkpoint, conservative_sac_step,
                                 stable_diffusion_step, freeze, world_update)
from scripts.stage5_train_diffusion import load_trained_policy
from utils import load_config, load_transition_batch
from utils.hybrid_replay import ReplayBank, MixedReplay


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
    return h.hexdigest()


def exclusive_torch_save(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:torch.save(data,f)


def sac_payload(sac, source):
    return {**source, **sac.checkpoint_state()}


def diff_payload(policy,cfg,source_sac,step):
    return {'stage':'stage6.1','policy_state_dict':policy.state_dict(),'config':cfg,
            'condition_type':'obs','obs_dim':source_sac.obs_dim,
            'condition_dim':source_sac.obs_dim,'action_dim':source_sac.action_dim,
            'action_low':source_sac.actor.action_low.detach().cpu().numpy(),
            'action_high':source_sac.actor.action_high.detach().cpu().numpy(), 'step':step}


def rollout_score(cfg,policy,dev,episode_seed,episodes,kind='diffusion'):
    """Development ONLY. Keeps test/final seeds untouched."""
    returns=[]
    for ep in range(episodes):
        s=int(episode_seed+ep)
        random.seed(s+333);np.random.seed((s+333)%(2**32));torch.manual_seed(s+333)
        env=make_env_from_config(cfg['env'],seed=s)
        try:
            state=reset_env(env,seed=s);ret=0.
            spec=infer_env_spec(env)
            for _ in range(int(cfg['env'].get('horizon',200))):
                if kind=='sac': a=policy.act(state,deterministic=True)
                else:
                    with torch.no_grad():
                        a=policy.sample(torch.as_tensor(state,dtype=torch.float32,device=dev).view(1,-1))[0].cpu().numpy()
                nxt,r,done,truncated,_=step_env_full(env,np.clip(a,spec.action_low,spec.action_high).astype(np.float32))
                ret+=float(r);state=nxt
                if done or truncated:break
            returns.append(ret)
        finally:env.close()
    return float(np.mean(returns))


def train(cfg, *, root=ROOT, device='cpu',smoke=False):
    cfg=copy.deepcopy(cfg)
    c=cfg['stage61']; seed=int(cfg['seed'])
    if smoke:
        c.update(online_steps=12,offline_updates=2,min_online_before_update=1,
                 eval_every=6,dev_episodes=2,world_update_interval=4,
                 world_updates_per_interval=1)
        cfg['output_dir']=f'runs/stage61_smoke/{c["variant"]}/s{seed}'
        for name in ('sac','world_model','diffusion','warm_diffusion'):
            c['outputs'][name]=f'checkpoints/stage61_smoke/{c["variant"]}/s{seed}/{name}.pt'
    validate(cfg)
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run in a Slurm GPU allocation')
    dev=torch.device(device)
    root=Path(root).resolve()
    run_dir=root/cfg['output_dir']
    checkpoint_paths={n:root/p for n,p in c['outputs'].items()}
    if any(p.exists() for p in (run_dir,*checkpoint_paths.values())):
        raise FileExistsError('Stage6.1 refuses existing outputs (no overwrite)')
    inputs={k:root/cfg[k]['checkpoint'] for k in ('sac','world_model','diffusion')}
    inputs.update(train=root/cfg['data']['train'],val=root/cfg['data']['val'])
    for label,p in inputs.items():
        if not p.is_file():raise FileNotFoundError(f'{label}: {p}')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if dev.type=='cuda':torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(int(cfg.get('torch_threads',1)))
    provenance={k:{'path':str(p.relative_to(root)),'sha256':file_sha(p)} for k,p in inputs.items()}
    offline_data=load_transition_batch(inputs['train'])
    val=load_transition_batch(inputs['val'])
    offline=ReplayBank.from_dataset(offline_data,seed=seed)
    teacher,raw_sac=build_sac_agent_from_checkpoint(inputs['sac'],device=dev)
    freeze(teacher)
    sac=build_hybrid_from_checkpoint(teacher,raw_sac,c,dev)
    world=ResidualWorldModelEnsemble.from_checkpoint(inputs['world_model'],device=dev)
    for p in world.parameters():p.requires_grad_(True)
    policy=load_trained_policy(inputs['diffusion'],cfg,teacher,dev)
    fixed_diffusion=copy.deepcopy(policy);freeze(fixed_diffusion)
    policy.train()
    if (sac.obs_dim,sac.action_dim)!=(world.obs_dim,world.action_dim):
        raise ValueError('World/SAC dimension mismatch')
    if offline_data.obs.shape[1]!=sac.obs_dim or offline_data.actions.shape[1]!=sac.action_dim:
        raise ValueError('Training data incompatible with SAC')
    if val.obs.shape[1]!=sac.obs_dim or val.actions.shape[1]!=sac.action_dim:
        raise ValueError('Val data incompatible with SAC')
    replay_online=ReplayBank(sac.obs_dim,sac.action_dim,int(c['online_buffer_capacity']),seed+900)
    replay=MixedReplay(offline,replay_online,seed=seed+901)
    policy_opt=torch.optim.Adam(policy.parameters(),lr=float(c['policy_lr']))
    world_opt=torch.optim.Adam(world.parameters(),lr=float(c['world_lr']))
    batch_size=int(c['batch_size']);variant=c['variant']
    update_sac=(variant=='conservative_full')
    update_world=variant in ('world_diffusion','conservative_full')
    update_diff=variant!='frozen'
    run_dir.mkdir(parents=True,exist_ok=False)
    (run_dir/'input_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    (run_dir/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    columns=['phase','env_step','offline_count','online_count','sac_critic_loss','sac_actor_loss',
             'sac_cql','sac_q_data','sac_q_policy','sac_bc','sac_reference','world_loss',
             'diff_loss','bc','q_loss','imagined_loss','q_mean','uncertainty',
             'teacher_anchor','fixed_diff_anchor','diff_grad']
    dev_rows=[];episodes=[];num_updates=0

    def step_update(phase,env_step,*,sac_on=False,world_on=False,diff_on=False,offline_fraction=1.):
        nonlocal num_updates
        batch,counts=replay.sample(batch_size,offline_fraction,dev)
        data={'phase':phase,'env_step':env_step,'offline_count':counts.offline,'online_count':counts.online}
        if sac_on:
            info=conservative_sac_step(sac,teacher,batch,c)
            data.update(sac_critic_loss=info['critic_loss'],sac_actor_loss=info['actor_loss'],
                        sac_cql=info['cql_penalty'],sac_q_data=info['q_data_mean'],
                        sac_q_policy=info['q_policy_mean'],sac_bc=info['bc_loss'],
                        sac_reference=info['anchor_loss'])
        if world_on:
            data['world_loss']=world_update(world,batch,world_opt,batch_size)
        if diff_on:
            data.update(stable_diffusion_step(policy,fixed_diffusion,world,teacher,batch,policy_opt,cfg))
        num_updates+=1
        writer.writerow(data)
        if num_updates%25==0:uf.flush()

    def diagnostic(env_step):
        """Never select models on final holdout. Store immutable dev snapshots."""
        warm=rollout_score(cfg,policy,dev,int(c['dev_seed']),int(c['dev_episodes']))
        sac_ret=rollout_score(cfg,sac,dev,int(c['dev_seed']),int(c['dev_episodes']),kind='sac')
        vals=[torch.as_tensor(x,dtype=torch.float32,device=dev)
              for x in (val.obs,val.actions,val.next_obs,val.rewards)]
        with torch.no_grad():
            metrics=world.validation_metrics(*vals)
            probe=vals[0][:min(256,len(vals[0]))]
            frozen_action,_=teacher.actor.sample(probe,deterministic=True,with_logprob=False)
            learned_action,_=sac.actor.sample(probe,deterministic=True,with_logprob=False)
            q_anchor=float(torch.minimum(sac.q1(probe,frozen_action),sac.q2(probe,frozen_action)).mean())
            actor_drift=float(((learned_action-frozen_action)/sac.actor.action_scale).square().mean())
        path=run_dir/'snapshots'/f'step_{env_step:07d}'
        if path.exists():raise FileExistsError(path)
        path.mkdir(parents=True)
        exclusive_torch_save(path/'sac.pt',sac_payload(sac,raw_sac))
        exclusive_torch_save(path/'world_model.pt',world.payload(env_step,metrics))
        exclusive_torch_save(path/'diffusion.pt',diff_payload(policy,cfg,teacher,env_step))
        info={'step':env_step,'diffusion_dev_return':warm,'sac_dev_return':sac_ret,
              'sac_q_on_teacher_actions':q_anchor,'sac_actor_drift':actor_drift,**metrics}
        dev_rows.append(info)
        with (run_dir/'dev_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            dw=csv.DictWriter(f,fieldnames=list(dev_rows[0]));dw.writeheader();dw.writerows(dev_rows)
        print('[stage61] dev',json.dumps(info),flush=True)

    def collect(obs, env_step):
        # Dedicated collection RNG isolates behavior-policy sampling from optimizer RNG.
        # With frozen_diffusion collection all variants visit comparable states.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if dev.type=='cuda' else []):
            torch.manual_seed(seed*100000 + env_step)
            if c['collection_policy']=='sac':return sac.act(obs,deterministic=False)
            used = fixed_diffusion if c['collection_policy']=='frozen_diffusion' else policy
            with torch.no_grad():
                t=torch.as_tensor(obs,dtype=torch.float32,device=dev).reshape(1,-1)
                return used.sample(t)[0].cpu().numpy().astype(np.float32)

    with (run_dir/'updates.csv').open('x',newline='',encoding='utf-8') as uf:
        writer=csv.DictWriter(uf,fieldnames=columns);writer.writeheader()
        for _ in range(int(c['offline_updates'])):
            step_update('offline_warmstart',0,diff_on=True,offline_fraction=1.)
        uf.flush()
        exclusive_torch_save(checkpoint_paths['warm_diffusion'],diff_payload(policy,cfg,teacher,0))
        diagnostic(0)  # dev evaluation after warmstart, prior to online adaptation
        if c['online_steps']:
            env=make_env_from_config(cfg['env'],seed=seed+10000)
            try:
                spec=infer_env_spec(env)
                if (spec.obs_dim,spec.action_dim)!=(sac.obs_dim,sac.action_dim):
                    raise ValueError('Environment dims mismatch')
                state=reset_env(env,seed=seed+10000);ret=0.;length=0
                with (run_dir/'episodes.csv').open('x',newline='',encoding='utf-8') as ef:
                    ew=csv.DictWriter(ef,fieldnames=['episode','env_step','length','return','terminated','truncated']);ew.writeheader()
                    for step in range(1,int(c['online_steps'])+1):
                        action=np.clip(collect(state,step),spec.action_low,spec.action_high).astype(np.float32)
                        nxt,r,terminated,truncated,_=step_env_full(env,action)
                        replay_online.add(state,action,r,nxt,terminated)
                        state=nxt;ret+=float(r);length+=1
                        if len(replay_online)>=int(c['min_online_before_update']):
                            do_sac = update_sac and step % int(c['sac_update_interval']) == 0
                            do_diff = update_diff and step % int(c['diffusion_update_interval']) == 0
                            n=max(int(c['sac_updates_per_step']) if do_sac else 0,
                                  int(c['diffusion_updates_per_step']) if do_diff else 0)
                            for j in range(n):
                                step_update('online',step,
                                    sac_on=do_sac and j<int(c['sac_updates_per_step']),
                                    diff_on=do_diff and j<int(c['diffusion_updates_per_step']),
                                    offline_fraction=float(c['offline_fraction']))
                            if (update_world and c['world_updates_per_interval'] and
                                    step%int(c['world_update_interval'])==0):
                                for _ in range(int(c['world_updates_per_interval'])):
                                    step_update('world',step,world_on=True,
                                        offline_fraction=float(c['offline_fraction_world']))
                        if terminated or truncated or length>=int(cfg['env'].get('horizon',200)):
                            row={'episode':len(episodes)+1,'env_step':step,'length':length,
                                 'return':ret,'terminated':int(terminated),'truncated':int(truncated)}
                            episodes.append(row);ew.writerow(row);ef.flush()
                            state=reset_env(env,seed=seed+10000+len(episodes));ret=0.;length=0
                        if step%int(c['eval_every'])==0 or step==int(c['online_steps']):
                            uf.flush();diagnostic(step)
            finally:env.close()
    best=max(dev_rows,key=lambda x:x['diffusion_dev_return'])
    final=dev_rows[-1]
    metrics={k:final[k] for k in ('next_obs_mse','reward_mse','disagreement')}
    exclusive_torch_save(checkpoint_paths['sac'],sac_payload(sac,raw_sac))
    exclusive_torch_save(checkpoint_paths['world_model'],world.payload(int(c['online_steps']),metrics))
    exclusive_torch_save(checkpoint_paths['diffusion'],diff_payload(policy,cfg,teacher,int(c['online_steps'])))
    summary={'stage':'stage6.1','variant':variant,'seed':seed,'offline_warmstart_updates':int(c['offline_updates']),
             'new_environment_interactions':int(c['online_steps']),
             'offline_dataset_size':len(offline),'online_buffer_size':len(replay_online),
             'num_updates':num_updates,'complete_episodes':len(episodes),
             'dev_best_step':best['step'],'dev_best_diffusion_return':best['diffusion_dev_return'],
             'dev_final_diffusion_return':final['diffusion_dev_return'],
             'best_snapshot':str((run_dir/'snapshots'/f'step_{best["step"]:07d}').relative_to(root)),
             'final_checkpoints':{k:str(p.relative_to(root)) for k,p in checkpoint_paths.items()},
             'world_val_metrics':metrics,'provenance':provenance,
             'warning':'Development return is used for selection. Test seeds 80000+ are reserved for once-only evaluation. No exact mid-episode resume.'}
    (run_dir/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return run_dir


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    print('[stage61] outputs',train(load_config(args.config),device=args.device,smoke=args.smoke),flush=True)

if __name__=='__main__':main()
