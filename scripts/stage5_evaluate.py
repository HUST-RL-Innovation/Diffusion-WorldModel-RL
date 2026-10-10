"""Paired-seed evaluation for SAC, diffusion and world-model planning baselines."""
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
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner, differentiable_ddim
from scripts.stage5_train_diffusion import build_policy, load_bc_weights, load_trained_policy
from utils import load_config


def run_episode(env, seed: int, policy_fn, horizon: int) -> float:
    obs = reset_env(env, seed=seed)
    total = 0.0
    for step in range(horizon):
        action = np.asarray(policy_fn(obs), dtype=np.float32).reshape(-1)
        obs, reward, terminated, truncated, _ = step_env_full(env, action)
        total += reward
        if terminated or truncated:
            break
    return total


def evaluate(cfg: dict, *, device='cpu', episodes: int | None = None,
             policies: list[str] | None = None, allow_unsafe_model: bool = False):
    torch.set_num_threads(int(cfg.get('torch_threads', 1)))
    sc = cfg['sac']
    sac, _ = build_sac_agent_from_checkpoint(ROOT / sc['checkpoint'], device=device)
    low, high = sac.actor.action_low.cpu().numpy(), sac.actor.action_high.cpu().numpy()
    dims = (sac.obs_dim, sac.action_dim, low, high)
    policy_names = policies if policies is not None else list(cfg['evaluation']['policies'])
    available = {'sac','diffusion_bc_ddpm','diffusion_bc_ddim','diffusion_rl_ddpm',
                 'diffusion_rl_ddim','wm_sac','wm_diffusion_bc','wm_diffusion_rl'}
    if any(name not in available for name in policy_names):
        raise ValueError(f'Unknown policies: {set(policy_names) - available}')
    need_world = any(name.startswith('wm_') for name in policy_names)
    need_bc = any('diffusion_bc' in name for name in policy_names)
    need_rl = any('diffusion_rl' in name for name in policy_names)
    world = None
    if need_world:
        world = ResidualWorldModelEnsemble.from_checkpoint(ROOT / cfg['world_model']['checkpoint'], device=device)
        vm = torch.load(ROOT / cfg['world_model']['checkpoint'], map_location=device, weights_only=False)['val_metrics']
        if vm.get('next_obs_mse', float('inf')) > float(cfg['world_model']['max_val_next_obs_mse']) or \
           vm.get('reward_mse', float('inf')) > float(cfg['world_model']['max_val_reward_mse']):
            if not allow_unsafe_model:
                raise RuntimeError(f'World model failed held-out MSE gate: {vm}. '
                                   'Inspect model quality or run --allow-unsafe-model explicitly.')
            print(f'WARNING: planning with model above validation error threshold: {vm}', flush=True)
    bc = None
    if need_bc:
        bc = build_policy(cfg, dims, device)
        load_bc_weights(bc, ROOT / cfg['diffusion']['initial_checkpoint'], device)
        bc.eval()
    rl = None
    if need_rl:
        rl = load_trained_policy(ROOT / cfg['diffusion']['checkpoint'], cfg, sac, device)
    agents = {'sac':lambda o:sac.act(o, deterministic=True)}
    def direct_act(model, obs, mode):
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
            a = differentiable_ddim(model, t) if mode == 'ddim' else model.sample(t)
            return a[0].cpu().numpy()
    if bc is not None:
        agents['diffusion_bc_ddpm'] = lambda o:direct_act(bc,o,'ddpm')
        agents['diffusion_bc_ddim'] = lambda o:direct_act(bc,o,'ddim')
    if rl is not None:
        agents['diffusion_rl_ddpm'] = lambda o:direct_act(rl,o,'ddpm')
        agents['diffusion_rl_ddim'] = lambda o:direct_act(rl,o,'ddim')
    if world is not None:
        pc = cfg['planner']
        params = dict(candidates=int(pc['candidates']),horizon=int(pc['horizon']),
                      gamma=float(sc.get('gamma',0.99)),
                      uncertainty_weight=float(pc['uncertainty_weight']),
                      sac_noise=float(pc.get('sac_noise',0.25)),
                      score_mode=str(pc.get('score_mode', 'world_full')),
                      trust_radius=pc.get('trust_radius', None))
        if 'wm_sac' in policy_names:
            obj = WorldModelPlanner(world, sac, None, source='sac', **params)
            agents['wm_sac'] = lambda o, planner=obj:planner.act(o, device)
        if 'wm_diffusion_bc' in policy_names:
            obj = WorldModelPlanner(world, sac, bc, source='diffusion', sampler='ddpm', **params)
            agents['wm_diffusion_bc'] = lambda o, planner=obj:planner.act(o, device)
        if 'wm_diffusion_rl' in policy_names:
            obj = WorldModelPlanner(world, sac, rl, source='diffusion', sampler='ddpm', **params)
            agents['wm_diffusion_rl'] = lambda o, planner=obj:planner.act(o, device)
    n = episodes if episodes is not None else int(cfg['evaluation']['episodes'])
    if n < 1: raise ValueError('episodes must be positive')
    seed = int(cfg['evaluation']['seed'])
    out_dir = ROOT / cfg['output_dir']; out_dir.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {}
    for name in policy_names:
        env = make_env_from_config(cfg['env'], seed=seed)
        try:
            values = []
            for episode in range(n):
                # Independent, reproducible policy RNG; same reset seed for all policies.
                rng_seed = seed + episode * 17 + 531
                np.random.seed(rng_seed); random.seed(rng_seed); torch.manual_seed(rng_seed)
                val = run_episode(env, seed + episode, agents[name], int(cfg['env'].get('horizon', 200)))
                values.append(val)
                rows.append({'policy':name,'episode':episode,'reset_seed':seed+episode,'return':val})
        finally:
            if hasattr(env, 'close'): env.close()
        summary[name] = {'n_episodes': n, 'mean':float(np.mean(values)),
                         'std':float(np.std(values,ddof=1)) if n>1 else 0.0,
                         'median':float(np.median(values))}
        print(f'[eval] {name}: {summary[name]["mean"]:.3f} +/- {summary[name]["std"]:.3f}',flush=True)
    with (out_dir/'evaluation_episodes.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=['policy','episode','reset_seed','return'])
        writer.writeheader(); writer.writerows(rows)
    (out_dir/'evaluation_summary.json').write_text(json.dumps({
        'evaluation_reset_seed':seed,'episodes_per_policy':n,
        'offline_training_real_env_steps':0,
        'evaluation_env_steps_upper_bound':len(policy_names)*n*int(cfg['env'].get('horizon',200)),
        'world_model_val_metrics':vm if need_world else None,
        'summary':summary
    },indent=2),encoding='utf-8')
    if n > 1:
        with (out_dir/'paired_deltas.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['policy','reference','mean_paired_delta','std_paired_delta','n'])
            by_name={name:np.array([r['return'] for r in rows if r['policy']==name]) for name in policy_names}
            base=by_name[policy_names[0]]
            for name in policy_names[1:]:
                diff=by_name[name]-base
                writer.writerow([name,policy_names[0],float(diff.mean()),float(diff.std(ddof=1)),n])
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/stage5_pendulum.yaml')
    p.add_argument('--episodes',type=int)
    p.add_argument('--policies', help='Comma-separated overrides')
    p.add_argument('--device',default='cpu')
    p.add_argument('--allow-unsafe-model',action='store_true')
    args=p.parse_args(argv)
    cfg=load_config(args.config)
    evaluate(cfg,device=args.device,episodes=args.episodes,
             policies=args.policies.split(',') if args.policies else None,
             allow_unsafe_model=args.allow_unsafe_model)

if __name__=='__main__': main()
