"""Stage5: trace matched K-candidate scores on Pendulum-v1 on-policy states.

Diagnostic only. Does not update network parameters or overwrite Stage5 evaluations.
Uses exact deterministic Pendulum-v1 equations as a short-horizon counterfactual
reference, NOT as a true long-horizon value oracle. Requires existing Stage5 models.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import make_env_from_config, reset_env, step_env_full
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from scripts.stage5_train_diffusion import load_trained_policy
from utils import load_config


def exact_pendulum_step(obs, actions, *, gravity=10., mass=1., length=1.,
                        dt=.05, max_speed=8., max_torque=2.):
    """Vectorized Gymnasium Pendulum-v1 transition/reward for obs=[cos,sin,omega].

    Computes the reward at the PRE-transition state, matching Pendulum-v1.
    Uses action clipping exactly as the environment. No terminal/time-limit logic.
    """
    assert obs.ndim == 2 and obs.shape[1] == 3
    assert actions.ndim == 2 and actions.shape[1] == 1
    th = torch.atan2(obs[:, 1], obs[:, 0])
    thdot = obs[:, 2]
    u = actions[:, 0].clamp(-max_torque, max_torque)
    reward = -(th.square() + 0.1 * thdot.square() + 0.001 * u.square())
    newdot = (thdot + (3. * gravity / (2. * length) * torch.sin(th)
                       + 3. / (mass * length ** 2) * u) * dt).clamp(-max_speed, max_speed)
    newth = th + newdot * dt
    new_obs = torch.stack((torch.cos(newth), torch.sin(newth), newdot), dim=1)
    return new_obs, reward


def min_q(teacher, states, actions):
    return torch.minimum(teacher.q1(states, actions), teacher.q2(states, actions)).reshape(-1)


def sac_action(teacher, states):
    return teacher.actor.sample(states, deterministic=True, with_logprob=False)[0]


@torch.no_grad()
def inspect_candidates(world, teacher, obs, candidates, *, horizon, gamma, uncertainty_weight, env):
    """Score all SAME candidates under Q-only, model reward, world-full and exact 1..H dynamics.

    Exact H-step + frozen terminal SAC Critic is a *surrogate*, not true Q(s,a).
    This isolates learned-model error from frozen-critic error.
    """
    if horizon not in (1, 2):
        raise ValueError('Diagnostic currently supports horizon 1 or 2 only')
    k, action_dim = candidates.shape
    states = obs.repeat(k, 1)
    actions = candidates
    q_only = min_q(teacher, states, actions)
    model_reward = torch.zeros(k, dtype=states.dtype, device=states.device)
    exact_reward = torch.zeros_like(model_reward)
    model_unc = torch.zeros_like(model_reward)
    model_state, real_state = states, states
    pred_first_obs, true_first_obs = None, None
    pred_first_reward, true_first_reward = None, None
    u = env.unwrapped
    kw = dict(gravity=float(u.g), mass=float(u.m), length=float(u.l),
              dt=float(u.dt), max_speed=float(u.max_speed), max_torque=float(u.max_torque))
    for t in range(horizon):
        # The future teacher actions are evaluated on each model's own predicted state.
        next_model, mr, unc = world.predict(model_state, actions if t == 0 else sac_action(teacher, model_state))
        next_real, rr = exact_pendulum_step(real_state, actions if t == 0 else sac_action(teacher, real_state), **kw)
        if t == 0:
            pred_first_obs, true_first_obs = next_model, next_real
            pred_first_reward, true_first_reward = mr, rr
        model_state, real_state = next_model, next_real
        model_reward = model_reward + gamma ** t * mr
        exact_reward = exact_reward + gamma ** t * rr
        model_unc = model_unc + gamma ** t * unc
    model_bootstrap = min_q(teacher, model_state, sac_action(teacher, model_state))
    exact_bootstrap = min_q(teacher, real_state, sac_action(teacher, real_state))
    model_full = model_reward - uncertainty_weight * model_unc + gamma ** horizon * model_bootstrap
    # Same Critic but exact Pendulum transition. Not a ground-truth long-horizon return.
    exact_full = exact_reward + gamma ** horizon * exact_bootstrap
    true_next_rmse = ((pred_first_obs - true_first_obs).square().mean(dim=1)).sqrt()
    true_reward_abs_error = (pred_first_reward - true_first_reward).abs()
    return dict(q_only=q_only, reward_only=model_reward, world_full=model_full,
                exact_h_reward=exact_reward, exact_h_bootstrapped=exact_full,
                model_h_bootstrapped_no_unc=model_reward + gamma ** horizon * model_bootstrap,
                world_penalty=uncertainty_weight * model_unc,
                disagreement=model_unc,
                first_next_rmse=true_next_rmse,
                first_reward_abs_error=true_reward_abs_error)


def argmax(value):
    return int(value.argmax().item())


def candidate_record(mode, seed, t, obs_np, candidates, scores, idx, teacher):
    ref = candidates[0]
    pick = candidates[idx]
    sac = sac_action(teacher, torch.tensor(obs_np[None], dtype=pick.dtype, device=pick.device))[0]
    low, high = teacher.actor.action_low, teacher.actor.action_high
    max_dist = 0.01 * (high - low)
    q_idx = argmax(scores['q_only'])
    reward_idx = argmax(scores['reward_only'])
    full_idx = argmax(scores['world_full'])
    exact_idx = argmax(scores['exact_h_bootstrapped'])
    rec = dict(mode=mode, reset_seed=seed, step=t, idx_selected=idx,
               idx_q=q_idx, idx_reward=reward_idx, idx_full=full_idx, idx_exact_surrogate=exact_idx,
               selected_action=float(pick[0]), first_action=float(ref[0]),
               sac_action=float(sac[0]), abs_selected=float(pick.abs().mean()),
               abs_first=float(ref.abs().mean()),
               dist_to_sac=float((pick-sac).abs().mean()),
               sat_selected=int(bool(torch.any(torch.minimum((pick-low).abs(), (pick-high).abs()) < max_dist))),
               sat_first=int(bool(torch.any(torch.minimum((ref-low).abs(), (ref-high).abs()) < max_dist))),
               selected_true_h_reward_delta=float(scores['exact_h_reward'][idx]-scores['exact_h_reward'][0]),
               selected_true_bootstrapped_delta=float(scores['exact_h_bootstrapped'][idx]-scores['exact_h_bootstrapped'][0]),
               selected_q_delta=float(scores['q_only'][idx]-scores['q_only'][0]),
               selected_model_reward_delta=float(scores['reward_only'][idx]-scores['reward_only'][0]),
               selected_full_delta=float(scores['world_full'][idx]-scores['world_full'][0]),
               selected_model_unc_delta=float(scores['world_penalty'][idx]-scores['world_penalty'][0]),
               selected_model_score_error=float(scores['model_h_bootstrapped_no_unc'][idx]-scores['exact_h_bootstrapped'][idx]),
               selected_next_obs_rmse=float(scores['first_next_rmse'][idx]),
               selected_reward_abs_error=float(scores['first_reward_abs_error'][idx]),
               oracle_surrogate_regret=float(scores['exact_h_bootstrapped'].max()-scores['exact_h_bootstrapped'][idx]),
               full_matches_exact=int(full_idx == exact_idx),
               q_matches_exact=int(q_idx == exact_idx),
               reward_matches_exact=int(reward_idx == exact_idx))
    return rec


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/stage5_pendulum.yaml')
    p.add_argument('--device', default='cpu')
    p.add_argument('--seeds', default='30000,30001,30002,30003,30004,30005,30006,30007,30008,30009,30014,30020,30033,30035,30036,30037,30046')
    p.add_argument('--probe-every', type=int, default=5)
    p.add_argument('--horizon', type=int, default=2, choices=[1,2])
    p.add_argument('--output', default='runs/stage5/action_probe')
    args = p.parse_args(argv)
    if args.probe_every < 1: p.error('probe-every must be >=1')
    cfg = load_config(args.config)
    if str(cfg['env']['id']) != 'Pendulum-v1':
        p.error('Exact dynamics diagnostic supports Pendulum-v1 only')
    torch.set_num_threads(int(cfg.get('torch_threads', 1)))
    device = torch.device(args.device)
    teacher, _ = build_sac_agent_from_checkpoint(ROOT / cfg['sac']['checkpoint'], device=device)
    teacher.eval()
    for param in teacher.parameters(): param.requires_grad_(False)
    world = ResidualWorldModelEnsemble.from_checkpoint(ROOT / cfg['world_model']['checkpoint'], device=device)
    diffusion = load_trained_policy(ROOT / cfg['diffusion']['checkpoint'], cfg, teacher, device)
    gamma = float(cfg['sac'].get('gamma', .99))
    unc_w = float(cfg['planner']['uncertainty_weight'])
    planner = WorldModelPlanner(world, teacher, diffusion, candidates=4, horizon=args.horizon,
                                gamma=gamma, uncertainty_weight=unc_w, source='diffusion',
                                sampler='ddpm', score_mode='world_full')
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    records, episodes = [], []
    seeds = list(dict.fromkeys(int(x) for x in args.seeds.split(',') if x.strip()))
    for mode in ['first', 'world_full']:
        for seed in seeds:
            env = make_env_from_config(cfg['env'], seed=seed)
            try:
                obs = reset_env(env, seed=seed)
                rng_seed = int(cfg['evaluation']['seed']) + (seed - int(cfg['evaluation']['seed'])) * 17 + 531
                # Match Stage5 evaluation RNG for episode reset_seed == seed.
                np.random.seed(rng_seed); random.seed(rng_seed); torch.manual_seed(rng_seed)
                total = 0.0
                logged = 0
                for step in range(int(cfg['env'].get('horizon', 200))):
                    ob = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1,-1)
                    with torch.no_grad():
                        if step % args.probe_every == 0:
                            cands = planner.propose(ob)[0]
                            scores = inspect_candidates(world, teacher, ob, cands,
                                horizon=args.horizon, gamma=gamma, uncertainty_weight=unc_w, env=env)
                            idx = 0 if mode == 'first' else argmax(scores['world_full'])
                            records.append(candidate_record(mode,seed,step,obs,cands,scores,idx,teacher))
                            action = cands[idx].detach().cpu().numpy().astype(np.float32)
                            logged += 1
                        else:
                            if mode == 'first':
                                action = planner.propose(ob)[0,0].detach().cpu().numpy().astype(np.float32)
                            else:
                                action = planner.select(ob)[0][0].detach().cpu().numpy().astype(np.float32)
                    obs, reward, terminated, truncated, _ = step_env_full(env, action)
                    total += reward
                    if terminated or truncated: break
                episodes.append(dict(mode=mode, reset_seed=seed, return_value=total, logged_states=logged))
                print(f'[probe] {mode} seed={seed} return={total:.3f} probed={logged}', flush=True)
            finally:
                if hasattr(env, 'close'): env.close()
    write_csv(out/'candidate_trace.csv',records)
    write_csv(out/'episode_returns.csv',episodes)
    metric_keys=['abs_selected','abs_first','dist_to_sac','sat_selected','sat_first',
                 'selected_true_h_reward_delta','selected_true_bootstrapped_delta',
                 'selected_q_delta','selected_model_reward_delta','selected_full_delta',
                 'selected_model_unc_delta','selected_model_score_error',
                 'selected_next_obs_rmse','selected_reward_abs_error',
                 'oracle_surrogate_regret','full_matches_exact','q_matches_exact','reward_matches_exact']
    summary={}
    for mode in ['first','world_full']:
        rows=[r for r in records if r['mode']==mode]
        ep=[r for r in episodes if r['mode']==mode]
        summary[mode]={'n_states':len(rows),'n_episodes':len(ep),
                       'mean_episode_return':float(np.mean([r['return_value'] for r in ep])),
                       'metrics':{name:float(np.mean([r[name] for r in rows])) for name in metric_keys}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'[probe] saved {out}', flush=True)
    for mode, info in summary.items():
        print('[probe-summary]',mode,json.dumps(info,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
