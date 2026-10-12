"""Stage6: offline diffusion warm-start + bounded online data collection and updates.

Requires pre-trained Stage5 SAC, world ensemble, and Stage5/5.1 Diffusion RL.
Strictly counts *new* environment steps; old offline data are NOT free samples.
No saved file under Stage5/5.1 is modified. No exact mid-episode resume yet.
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
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from envs import make_env_from_config, reset_env, step_env_full, infer_env_spec
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, WorldModelPlanner
from models.stage6 import validate_stage6_config, policy_update, world_update, checkpoint_payload
from scripts.stage5_train_diffusion import load_trained_policy
from utils import load_config, load_transition_batch
from utils.hybrid_replay import ReplayBank, MixedReplay


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def safe_save(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        torch.save(payload, f)


def _np_float(a):
    return np.asarray(a, dtype=np.float32)


def train(cfg: dict, *, root: Path = ROOT, device: str = 'cpu', smoke: bool = False):
    cfg = copy.deepcopy(cfg)
    validate_stage6_config(cfg)
    opts = cfg['stage6']
    if smoke:
        opts.update(offline_updates=2, online_steps=12,
                    min_online_before_update=1, world_update_interval=4,
                    world_updates_per_interval=1, snapshot_every=10_000)
        cfg['output_dir'] = f"runs/stage6_smoke/s{cfg['seed']}"
        for name in ('sac', 'world_model', 'diffusion'):
            cfg[name]['online_checkpoint'] = f"checkpoints/stage6_smoke/s{cfg['seed']}/{name}.pt"
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run under Slurm GPU allocation')
    dev = torch.device(device)
    root = Path(root).resolve()
    run_dir = root / cfg['output_dir']
    destinations = [run_dir] + [root / cfg[n]['online_checkpoint']
                                for n in ('sac', 'world_model', 'diffusion')]
    if any(p.exists() for p in destinations):
        raise FileExistsError('Stage6 refuses existing outputs: ' + ', '.join(str(p) for p in destinations if p.exists()))
    sources = {"offline_data": root / cfg['data']['train'],
               "heldout_val": root / cfg['data']['val'],
               "sac": root / cfg['sac']['checkpoint'],
               "world": root / cfg['world_model']['checkpoint'],
               "diffusion": root / cfg['diffusion']['checkpoint']}
    for label, path in sources.items():
        if not path.is_file(): raise FileNotFoundError(f'{label}: {path}')
    seed = int(cfg['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if dev.type == 'cuda': torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(int(cfg.get('torch_threads', 1)))
    provenance = {k: {"path": str(p.relative_to(root)), "sha256": sha256(p)}
                  for k, p in sources.items()}
    offline_data = load_transition_batch(sources['offline_data'])
    offline = ReplayBank.from_dataset(offline_data, seed=seed)
    sac, sac_original = build_sac_agent_from_checkpoint(sources['sac'], device=dev)
    world = ResidualWorldModelEnsemble.from_checkpoint(sources['world'], device=dev)
    policy = load_trained_policy(sources['diffusion'], cfg, sac, dev)
    sac.train(); world.train(); policy.train()
    for parameter in world.parameters(): parameter.requires_grad_(True)
    if world.obs_dim != sac.obs_dim or world.action_dim != sac.action_dim:
        raise ValueError('World and SAC dimensions differ')
    if offline_data.obs.shape[1] != sac.obs_dim or offline_data.actions.shape[1] != sac.action_dim:
        raise ValueError('Offline dataset observation/action dimension mismatch')
    val = load_transition_batch(sources['heldout_val'])
    if val.obs.shape[1] != sac.obs_dim or val.actions.shape[1] != sac.action_dim:
        raise ValueError('Validation shape mismatch')
    online = ReplayBank(sac.obs_dim, sac.action_dim,
                        int(opts['online_buffer_capacity']), seed + 900)
    replay = MixedReplay(offline, online, seed=seed + 901)
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(opts['policy_lr']))
    world_opt = torch.optim.Adam(world.parameters(), lr=float(opts['world_lr']))
    batch_size = int(opts['batch_size'])
    planner = None
    if opts['collection_policy'] == 'wm_diffusion':
        p = cfg['planner']
        planner = WorldModelPlanner(world, sac, policy, source='diffusion', sampler='ddpm',
                   candidates=int(p['candidates']), horizon=int(p['horizon']),
                   gamma=float(cfg['sac'].get('gamma', 0.99)),
                   uncertainty_weight=float(p['uncertainty_weight']),
                   score_mode=str(p.get('score_mode', 'world_full')),
                   trust_radius=p.get('trust_radius', 1.0))
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'input_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    columns = ['phase', 'env_step', 'update', 'offline_count', 'online_count', 'sac_q_loss',
               'sac_actor_loss', 'world_loss', 'diffusion_loss', 'bc', 'q_loss',
               'imagined_loss', 'anchor', 'q_mean', 'model_disagreement', 'policy_grad_norm']
    logging_file = run_dir / 'updates.csv'
    online_returns = []
    episodes_done = 0
    optimizer_steps = 0

    def learn_once(phase: str, env_step: int, update_sac: bool, update_world: bool,
                   update_diffusion: bool, offline_fraction: float):
        nonlocal optimizer_steps
        batch, counts = replay.sample(batch_size, offline_fraction, dev)
        result = {'phase': phase, 'env_step': env_step, 'update': optimizer_steps + 1,
                  'offline_count': counts.offline, 'online_count': counts.online,
                  'sac_q_loss': '', 'sac_actor_loss': '', 'world_loss': '',
                  'diffusion_loss': '', 'bc': '', 'q_loss': '', 'imagined_loss': '',
                  'anchor': '', 'q_mean': '', 'model_disagreement': '', 'policy_grad_norm': ''}
        if update_sac:
            sac_result = sac.update(batch)
            result['sac_q_loss'] = sac_result['q1_loss'] + sac_result['q2_loss']
            result['sac_actor_loss'] = sac_result['actor_loss']
        if update_world:
            result['world_loss'] = world_update(world, batch, world_opt, batch_size)
        if update_diffusion:
            info = policy_update(policy, world, sac, batch, optimizer, cfg)
            result.update(diffusion_loss=info['loss'], bc=info['bc'], q_loss=info['q_loss'],
                          imagined_loss=info['imagined_loss'], anchor=info['anchor'],
                          q_mean=info['q_mean'], model_disagreement=info['model_disagreement'],
                          policy_grad_norm=info['grad_norm'])
        optimizer_steps += 1
        writer.writerow(result)
        if optimizer_steps % 25 == 0: log_handle.flush()

    def collect_action(obs):
        if opts['collection_policy'] == 'sac':
            return sac.act(obs, deterministic=False)
        t = torch.as_tensor(obs, dtype=torch.float32, device=dev).reshape(1, -1)
        with torch.no_grad():
            if planner is not None:
                a, _ = planner.select(t)
            else:
                a = policy.sample(t)
        return a[0].detach().cpu().numpy().astype(np.float32)

    with logging_file.open('x', newline='', encoding='utf-8') as log_handle:
        writer = csv.DictWriter(log_handle, fieldnames=columns); writer.writeheader()
        # Offline phase: only Diffusion RL warm-start; freeze initial SAC/world models.
        for i in range(int(opts['offline_updates'])):
            learn_once('offline', 0, update_sac=False, update_world=False,
                       update_diffusion=True, offline_fraction=1.0)
        if opts['offline_updates']: log_handle.flush()

        if opts['online_steps'] > 0:
            env = make_env_from_config(cfg['env'], seed=seed + 10_000)
            try:
                spec = infer_env_spec(env)
                if (spec.obs_dim, spec.action_dim) != (sac.obs_dim, sac.action_dim):
                    raise ValueError('Environment dimension mismatch')
                low, high = spec.action_low, spec.action_high
                state = reset_env(env, seed=seed + 10_000)
                episode_return, episode_length = 0.0, 0
                with (run_dir / 'episodes.csv').open('x', newline='', encoding='utf-8') as episode_handle:
                    ep_writer = csv.DictWriter(episode_handle, fieldnames=['episode', 'end_step', 'length', 'return', 'terminated', 'truncated'])
                    ep_writer.writeheader()
                    for env_step in range(1, int(opts['online_steps']) + 1):
                        action = np.clip(collect_action(state), low, high).astype(np.float32)
                        ns, reward, terminated, truncated, _ = step_env_full(env, action)
                        # True termination only; time-limit truncation must bootstrap.
                        online.add(state, action, reward, ns, terminated)
                        state = ns; episode_return += reward; episode_length += 1
                        if len(online) >= int(opts['min_online_before_update']):
                            count = max(int(opts['sac_updates_per_step']), int(opts['diffusion_updates_per_step']))
                            for j in range(count):
                                learn_once('online', env_step,
                                           update_sac=j < int(opts['sac_updates_per_step']),
                                           update_world=False,
                                           update_diffusion=j < int(opts['diffusion_updates_per_step']),
                                           offline_fraction=float(opts['offline_fraction']))
                            if (int(opts['world_updates_per_interval']) and
                                    env_step % int(opts['world_update_interval']) == 0):
                                for _ in range(int(opts['world_updates_per_interval'])):
                                    learn_once('world', env_step, update_sac=False,
                                               update_world=True, update_diffusion=False,
                                               offline_fraction=float(opts['offline_fraction_world']))
                        if terminated or truncated or episode_length >= int(cfg['env'].get('horizon', 200)):
                            episodes_done += 1
                            online_returns.append(float(episode_return))
                            ep_writer.writerow({'episode': episodes_done, 'end_step': env_step,
                                                 'length': episode_length, 'return': episode_return,
                                                 'terminated': int(terminated), 'truncated': int(truncated)})
                            episode_handle.flush()
                            state = reset_env(env, seed=seed + 10_000 + episodes_done)
                            episode_return, episode_length = 0.0, 0
                        if opts['snapshot_every'] and env_step % int(opts['snapshot_every']) == 0:
                            # Debug snapshot: not an exact restartable state of arbitrary Gym environments.
                            safe_save(run_dir / 'snapshots' / f'envstep_{env_step:07d}.pt',
                                      {'online_steps_done':env_step, 'policy_state_dict':policy.state_dict(),
                                       'world_state':world.payload(env_step), 'sac_state':sac.checkpoint_state()})
                        if env_step % 100 == 0 or env_step == int(opts['online_steps']):
                            print(f'[stage6] env_step={env_step}/{opts["online_steps"]} '
                                  f'online_buffer={len(online)} updates={optimizer_steps}', flush=True)
            finally:
                env.close()
    # End of training: validate on held-out offline data only; no leakage into model updates.
    val_arrays = [torch.as_tensor(a, dtype=torch.float32, device=dev)
                  for a in (val.obs, val.actions, val.next_obs, val.rewards)]
    with torch.no_grad(): val_metrics = world.validation_metrics(*val_arrays)
    online_data = {key: getattr(online, key)[:len(online)].copy()
                   for key in ('obs', 'actions', 'rewards', 'next_obs', 'terminals')}
    paths = {name: root / cfg[name]['online_checkpoint'] for name in ('sac', 'world_model', 'diffusion')}
    for name in paths: paths[name].parent.mkdir(parents=True, exist_ok=True)
    # Saves independent component checkpoints loadable via existing Stage5 utilities.
    policy_ckpt = {
       'policy_state_dict': policy.state_dict(), 'config':cfg,
       'condition_type':'obs', 'obs_dim':sac.obs_dim, 'condition_dim':sac.obs_dim,
       'action_dim':sac.action_dim,
       'action_low':sac.actor.action_low.detach().cpu().numpy(),
       'action_high':sac.actor.action_high.detach().cpu().numpy(),
       'step':optimizer_steps, 'stage':'stage6', 'provenance':provenance,
    }
    updated_sac = {**sac_original, **sac.checkpoint_state()}
    updated_world = world.payload(int(opts['online_steps']), val_metrics)
    safe_save(paths['diffusion'], policy_ckpt)
    safe_save(paths['sac'], updated_sac)
    safe_save(paths['world_model'], updated_world)
    safe_save(run_dir / 'training_state.pt', checkpoint_payload(
        cfg, policy=policy, sac=sac, world=world, policy_optimizer=optimizer,
        world_optimizer=world_opt, offline_updates_done=int(opts['offline_updates']),
        online_steps_done=int(opts['online_steps']), online_transitions=online_data,
        provenance=provenance))
    (run_dir / 'summary.json').write_text(json.dumps({
        'seed':seed, 'offline_dataset_transitions':len(offline),
        'offline_updates':int(opts['offline_updates']),
        'new_environment_interactions':int(opts['online_steps']),
        'online_buffer_transitions':len(online), 'complete_online_episodes':episodes_done,
        'complete_online_episode_mean_return':float(np.mean(online_returns)) if online_returns else None,
        'total_learning_updates':optimizer_steps, 'world_val_metrics':val_metrics,
        'checkpoint_paths':{k:str(v.relative_to(root)) for k,v in paths.items()},
        'note':'Online collection from simulation is real environment interaction (not model imagination). '
               'SAC auxiliary actor is also updated; SAC sample efficiency must be separately controlled. '
               'Intermediate snapshots do not save the Gym environment state.'
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/stage6_pendulum_s43.yaml')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true', help='2 offline updates, 12 env steps; isolated smoke outputs')
    args = parser.parse_args(argv)
    out = train(load_config(args.config), device=args.device, smoke=args.smoke)
    print(f'[stage6] result: {out}')

if __name__ == '__main__': main()
