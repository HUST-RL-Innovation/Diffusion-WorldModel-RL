"""Stage6.1 once-only final holdout comparison: source, warmstart, final, dev-best.

Use 80000+ seeds for reporting, not for checkpoint selection or hyperparameters.
"""
from __future__ import annotations
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from envs import make_env_from_config,reset_env,step_env_full,infer_env_spec
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble,WorldModelPlanner
from scripts.stage5_train_diffusion import load_trained_policy
from utils import load_config


def evaluate(cfg, *, root=ROOT, device='cpu',episodes=None):
    root=Path(root).resolve();dev=torch.device(device)
    c=cfg['stage61'];out=root/cfg['output_dir']/'evaluation'
    if out.exists():raise FileExistsError(f'Refusing to overwrite {out}')
    count=int(cfg['evaluation']['episodes'] if episodes is None else episodes)
    if count<1:raise ValueError('episodes must be positive')
    seed=int(cfg['evaluation']['seed'])
    if set(range(seed,seed+count)).intersection(range(int(c['dev_seed']),int(c['dev_seed'])+int(c['dev_episodes']))):
        raise ValueError('Final evaluation intersects development evaluation seeds')
    summary=json.loads((root/cfg['output_dir']/'summary.json').read_text(encoding='utf-8'))
    base_sac,_=build_sac_agent_from_checkpoint(root/cfg['sac']['checkpoint'],device=dev)
    final_sac,_=build_sac_agent_from_checkpoint(root/c['outputs']['sac'],device=dev)
    best_dir=root/summary['best_snapshot']
    best_sac,_=build_sac_agent_from_checkpoint(best_dir/'sac.pt',device=dev)
    base_world=ResidualWorldModelEnsemble.from_checkpoint(root/cfg['world_model']['checkpoint'],device=dev)
    final_world=ResidualWorldModelEnsemble.from_checkpoint(root/c['outputs']['world_model'],device=dev)
    best_world=ResidualWorldModelEnsemble.from_checkpoint(best_dir/'world_model.pt',device=dev)
    base_diff=load_trained_policy(root/cfg['diffusion']['checkpoint'],cfg,base_sac,dev)
    warm_diff=load_trained_policy(root/c['outputs']['warm_diffusion'],cfg,base_sac,dev)
    final_diff=load_trained_policy(root/c['outputs']['diffusion'],cfg,final_sac,dev)
    best_diff=load_trained_policy(best_dir/'diffusion.pt',cfg,best_sac,dev)
    agents={'sac_source':base_sac,'sac_final':final_sac,
            'diffusion_source':base_diff,'diffusion_warmstart':warm_diff,
            'diffusion_final':final_diff,'diffusion_dev_best':best_diff}
    gates={}
    for name,world in [('source',base_world),('final',final_world),('best',best_world)]:
        if name=='source':
            # Stage5 source world gate may lack validation metadata.
            gates[name]=None
        else:
            ckpt=torch.load(root/(c['outputs']['world_model'] if name=='final' else str(Path(summary['best_snapshot'])/'world_model.pt')),
                            map_location='cpu',weights_only=False)
            val=ckpt.get('val_metrics',{})
            gates[name]=(val.get('next_obs_mse',float('inf'))<=float(cfg['world_model']['max_val_next_obs_mse']) and
                         val.get('reward_mse',float('inf'))<=float(cfg['world_model']['max_val_reward_mse']))
    pc=cfg['planner'];kwargs=dict(candidates=int(pc['candidates']),horizon=int(pc['horizon']),
                               gamma=float(cfg['sac'].get('gamma',0.99)),
                               uncertainty_weight=float(pc['uncertainty_weight']),
                               score_mode=str(pc.get('score_mode','world_full')),
                               trust_radius=pc.get('trust_radius',1.),sampler='ddpm',source='diffusion')
    # Planning evaluation uses only source + final; best is chosen by Diffusion dev return.
    if gates['final']:
        agents['planner_final']=WorldModelPlanner(final_world,final_sac,final_diff,**kwargs)
        agents['planner_source']=WorldModelPlanner(base_world,base_sac,base_diff,**kwargs)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for name,agent in agents.items():
        for ep in range(count):
            s=seed+ep
            random.seed(s+531);np.random.seed((s+531)%(2**32));torch.manual_seed(s+531)
            env=make_env_from_config(cfg['env'],seed=s)
            try:
                state=reset_env(env,seed=s);ret=0.;length=0;spec=infer_env_spec(env)
                for _ in range(int(cfg['env'].get('horizon',200))):
                    if name.startswith('sac_'):
                        action=agent.act(state,deterministic=True)
                    elif name.startswith('planner_'):
                        action=agent.act(state,device=dev)
                    else:
                        with torch.no_grad():
                            action=agent.sample(torch.as_tensor(state,dtype=torch.float32,device=dev).reshape(1,-1))[0].cpu().numpy()
                    state,r,terminated,truncated,_=step_env_full(env,np.clip(action,spec.action_low,spec.action_high).astype(np.float32))
                    ret+=float(r);length+=1
                    if terminated or truncated:break
                rows.append({'policy':name,'episode':ep,'reset_seed':s,'return':ret,'length':length})
            finally:env.close()
    with (out/'evaluation_episodes.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    grouped={name:{int(r['reset_seed']):float(r['return']) for r in rows if r['policy']==name} for name in agents}
    summary_out={'variant':c['variant'],'train_seed':int(cfg['seed']),'eval_episodes':count,
                 'test_reset_seeds':list(range(seed,seed+count)),'world_gates':gates,
                 'dev_best_step':summary['dev_best_step'],'new_environment_interactions':summary['new_environment_interactions'],
                 'means':{name:float(np.mean(list(ret.values()))) for name,ret in grouped.items()}}
    comparisons=[('diffusion_warmstart','diffusion_source'),('diffusion_final','diffusion_warmstart'),
                 ('diffusion_dev_best','diffusion_warmstart'),('sac_final','sac_source'),
                 ('planner_final','planner_source')]
    summary_out['paired']={}
    for new,old in comparisons:
        if new not in grouped or old not in grouped:continue
        diffs=np.asarray([grouped[new][s]-grouped[old][s] for s in range(seed,seed+count)])
        summary_out['paired'][f'{new}-minus-{old}']={
            'mean':float(diffs.mean()),'std':float(diffs.std(ddof=1)) if len(diffs)>1 else 0.}
    (out/'evaluation_summary.json').write_text(json.dumps(summary_out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary_out,ensure_ascii=False,indent=2),flush=True)
    return summary_out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--episodes',type=int)
    a=parser.parse_args()
    evaluate(load_config(a.config),device=a.device,episodes=a.episodes)

if __name__=='__main__':main()
