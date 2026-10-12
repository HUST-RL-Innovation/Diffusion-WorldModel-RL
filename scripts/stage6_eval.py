"""Paired Stage6 evaluation: original SAC/Diffusion/WM vs online adapted models.

Uses final holdout reset seeds (never consumed by online training). Does not train.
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
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from envs import make_env_from_config, reset_env, step_env_full
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from scripts.stage5_train_diffusion import load_trained_policy
from utils import load_config


def evaluate(cfg, *, root: Path = ROOT, device='cpu', episodes=None, allow_unsafe_model=False):
    root = Path(root)
    dev = torch.device(device)
    seed = int(cfg['evaluation']['seed'])
    count = int(episodes if episodes is not None else cfg['evaluation']['episodes'])
    if count < 1: raise ValueError('episodes must be positive')
    sac_old, _ = build_sac_agent_from_checkpoint(root / cfg['sac']['checkpoint'], device=dev)
    sac_new, _ = build_sac_agent_from_checkpoint(root / cfg['sac']['online_checkpoint'], device=dev)
    world_old = ResidualWorldModelEnsemble.from_checkpoint(root / cfg['world_model']['checkpoint'], device=dev)
    world_new = ResidualWorldModelEnsemble.from_checkpoint(root / cfg['world_model']['online_checkpoint'], device=dev)
    diff_old = load_trained_policy(root / cfg['diffusion']['checkpoint'], cfg, sac_old, dev)
    diff_new = load_trained_policy(root / cfg['diffusion']['online_checkpoint'], cfg, sac_new, dev)
    world_checkpoint = torch.load(root / cfg['world_model']['online_checkpoint'], map_location=dev, weights_only=False)
    vm = world_checkpoint.get('val_metrics', {})
    passes_gate = (vm.get('next_obs_mse', float('inf')) <= float(cfg['world_model']['max_val_next_obs_mse'])
                  and vm.get('reward_mse', float('inf')) <= float(cfg['world_model']['max_val_reward_mse']))
    if not passes_gate and not allow_unsafe_model:
        raise RuntimeError(f'Updated world fails offline heldout MSE gate: {vm}. '
                           'Only use --allow-unsafe-model if you knowingly want an unsafe comparison.')
    pc = cfg['planner']
    args = dict(candidates=int(pc['candidates']), horizon=int(pc['horizon']),
                gamma=float(cfg['sac'].get('gamma', .99)),
                uncertainty_weight=float(pc['uncertainty_weight']),
                score_mode=str(pc.get('score_mode','world_full')),
                trust_radius=pc.get('trust_radius',1.0), sampler='ddpm', source='diffusion')
    old_planner = WorldModelPlanner(world_old, sac_old, diff_old, **args)
    new_planner = WorldModelPlanner(world_new, sac_new, diff_new, **args)
    models = [('sac_offline',sac_old), ('sac_online',sac_new),
              ('diffusion_offline',diff_old), ('diffusion_online',diff_new),
              ('planner_offline',old_planner), ('planner_online',new_planner)]
    def action(name, model, state):
        if name.startswith('sac_'): return model.act(state, deterministic=True)
        if name.startswith('planner_'): return model.act(state, device=dev)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=dev).reshape(1,-1)
        with torch.no_grad(): return model.sample(state_t)[0].cpu().numpy()
    out = root / cfg['output_dir'] / 'evaluation'
    if out.exists(): raise FileExistsError(f'Refusing to overwrite evaluation: {out}')
    out.mkdir(parents=True)
    rows = []
    for name, model in models:
        env = make_env_from_config(cfg['env'], seed=seed)
        try:
            for ep in range(count):
                episode_seed = seed + ep
                # Paired environment resets + paired policy noise across methods.
                random.seed(episode_seed + 531)
                np.random.seed((episode_seed + 531) % (2**32))
                torch.manual_seed(episode_seed + 531)
                state = reset_env(env, seed=episode_seed)
                ret = 0.0
                duration = 0
                for _ in range(int(cfg['env'].get('horizon',200))):
                    act = np.asarray(action(name,model,state),dtype=np.float32).reshape(-1)
                    state, r, done, timeout, _ = step_env_full(env, act)
                    ret += r;duration += 1
                    if done or timeout:break
                rows.append({'policy':name,'episode':ep,'reset_seed':episode_seed,
                             'return':ret,'length':duration})
        finally: env.close()
    with (out / 'evaluation_episodes.csv').open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary = {}
    for name,_ in models:
        x = np.asarray([r['return'] for r in rows if r['policy']==name])
        summary[name] = {'mean_return':float(x.mean()), 'std_return':float(x.std(ddof=1)) if len(x)>1 else 0., 'n':len(x)}
    for old,new in [('sac_offline','sac_online'),('diffusion_offline','diffusion_online'),('planner_offline','planner_online')]:
        a = np.asarray([r['return'] for r in rows if r['policy']==old]);b=np.asarray([r['return'] for r in rows if r['policy']==new]);d=b-a
        summary[f'{new}_minus_{old}']={'mean_paired_delta':float(d.mean()),'std_paired_delta':float(d.std(ddof=1)) if len(d)>1 else 0.}
    summary['world_model_validation_gate_passed']=bool(passes_gate)
    (out/'evaluation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/stage6_pendulum_s43.yaml')
    p.add_argument('--device',default='cpu')
    p.add_argument('--episodes',type=int)
    p.add_argument('--allow-unsafe-model',action='store_true')
    args=p.parse_args(argv)
    evaluate(load_config(args.config),device=args.device,episodes=args.episodes,
             allow_unsafe_model=args.allow_unsafe_model)

if __name__=='__main__':main()
