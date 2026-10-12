"""Isolated Stage5.1 re-training with bootstrap ablation and immutable snapshots.

- Full replay and ablated Imagine share BC initialization, frozen teacher/world,
  minibatch generator and policy RNG (same seed, identical 4000-step budget).
- Logs each objective and snapshots 0/50/100/250/.../4000.
- Does NOT compute probes inside training (to keep the training random stream exact).
- Does NOT create an evaluation result or touch archived Stage5/Stage5.1 weights.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.stage51_supp_config import SNAPSHOTS, name, tasks, validate
from scripts.stage5_train_diffusion import build_policy, load_bc_weights
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble
from models.stage5.policy import diffusion_rl_loss
from utils import load_config, load_transition_batch


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def output_paths(cfg, smoke_steps: int | None):
    out = ROOT / cfg['output_dir']
    ckpt = ROOT / cfg['diffusion']['checkpoint']
    if smoke_steps is not None:
        out = ROOT / 'runs/stage51_supplement_smoke' / cfg['stage51_supplement']['variant'] / f"s{cfg['seed']}"
        ckpt = ROOT / 'checkpoints/stage51_supplement_smoke' / cfg['stage51_supplement']['variant'] / f"s{cfg['seed']}" / 'diffusion_rl.pt'
    return out, ckpt


def save_snapshot(path: Path, policy, cfg: dict, step: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        torch.save({'policy_state_dict': policy.state_dict(), 'step': step,
                    'config': cfg, 'condition_type':'obs',
                    'obs_dim': policy.denoiser.condition_dim,
                    'condition_dim': policy.denoiser.condition_dim,
                    'action_dim': policy.action_dim}, f)


def train_one(config_path: Path, *, device: str = 'cpu', smoke_steps: int | None = None):
    cfg = load_config(config_path)
    variant, seed = validate(cfg)
    if config_path.resolve() != name(variant, seed).resolve():
        raise ValueError('Use registered config path, not a modified copy')
    if smoke_steps is not None and not 1 <= smoke_steps <= 10:
        raise ValueError('--smoke-steps must be 1..10')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use a Slurm GPU allocation')
    out_dir, ckpt = output_paths(cfg, smoke_steps)
    # Fail closed BEFORE loading large models or writing anything.
    if out_dir.exists() or ckpt.exists() or ckpt.parent.exists():
        raise FileExistsError(f'Refusing existing output/checkpoint: {out_dir} / {ckpt}')
    inputs = {k: ROOT / v for k, v in {
        'sac': cfg['sac']['checkpoint'],
        'world': cfg['world_model']['checkpoint'],
        'bc': cfg['diffusion']['initial_checkpoint'],
        'train_data': cfg['data']['train'],
        'config': str(config_path.relative_to(ROOT))}.items()}
    for p in inputs.values():
        if not p.is_file():
            raise FileNotFoundError(f'Required input missing: {p}')

    torch.set_num_threads(int(cfg.get('torch_threads', 1)))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device == 'cuda': torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    data = load_transition_batch(inputs['train_data'])
    teacher, _ = build_sac_agent_from_checkpoint(inputs['sac'], device=dev)
    for p in teacher.parameters(): p.requires_grad_(False)
    teacher.eval()
    world = ResidualWorldModelEnsemble.from_checkpoint(inputs['world'], device=dev)
    if (teacher.obs_dim, teacher.action_dim) != (world.obs_dim, world.action_dim):
        raise ValueError('Teacher/world dimensions differ')
    low = teacher.actor.action_low.detach().cpu().numpy()
    high = teacher.actor.action_high.detach().cpu().numpy()
    policy = build_policy(cfg, (teacher.obs_dim, teacher.action_dim, low, high), dev)
    load_bc_weights(policy, inputs['bc'], dev)
    t = cfg['diffusion']['training']
    opt = torch.optim.Adam(policy.parameters(), lr=float(t['lr']))
    obs = torch.as_tensor(data.obs, dtype=torch.float32, device=dev)
    act = torch.as_tensor(data.actions, dtype=torch.float32, device=dev)
    if obs.shape[1] != teacher.obs_dim or act.shape[1] != teacher.action_dim:
        raise ValueError('Data shape mismatch')
    steps = smoke_steps if smoke_steps is not None else int(t['steps'])
    snapshots = (0, 1, steps) if smoke_steps is not None else SNAPSHOTS
    snapshots = set(snapshots)
    if max(snapshots) > steps:
        raise ValueError('Snapshots require complete training')
    config_saved = dict(cfg)
    config_saved['diffusion'] = dict(cfg['diffusion'])
    config_saved['diffusion']['checkpoint'] = str(ckpt.relative_to(ROOT))
    config_saved['output_dir'] = str(out_dir.relative_to(ROOT))
    # Store input identities before running; no optimizer state / weights in Git.
    out_dir.mkdir(parents=True, exist_ok=False)
    ckpt.parent.mkdir(parents=True, exist_ok=False)
    meta = {'variant': variant, 'seed': seed, 'device': device, 'steps':steps,
            'bootstrap_weight': float(t['bootstrap_weight']),
            'weights': {k:float(t[k]) for k in ('bc_weight','q_weight','imagined_weight','anchor_weight')},
            'input_sha256': {k: sha256(v) for k,v in inputs.items()},
            'snapshots': sorted(snapshots), 'smoke': smoke_steps is not None}
    with (out_dir / 'train_provenance.json').open('x', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    save_snapshot(ckpt.parent/'snapshots'/'step00000.pt', policy, config_saved, 0)
    log = out_dir / 'diffusion_training.csv'
    fields = ['step','loss','bc','q_loss','imagined_loss','anchor','q_mean','imagined_return',
              'model_disagreement','bootstrap_weight']
    with log.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for step in range(1, steps+1):
            ids = rng.integers(0, len(data), size=int(t['batch_size']))
            indices = torch.as_tensor(ids, device=dev)
            loss, info = diffusion_rl_loss(policy, obs[indices], act[indices], world, teacher,
                 gamma=float(cfg['sac'].get('gamma', 0.99)),
                 horizon=int(t['imagination_horizon']),
                 bc_weight=float(t['bc_weight']), q_weight=float(t['q_weight']),
                 imagined_weight=float(t['imagined_weight']),
                 anchor_weight=float(t['anchor_weight']),
                 uncertainty_weight=float(t['uncertainty_weight']),
                 bootstrap_weight=float(t['bootstrap_weight']))
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(),float(t.get('clip_grad',5.0)))
            opt.step()
            if step == 1 or step%int(t['log_every']) == 0 or step==steps:
                writer.writerow({'step': step, **info, 'bootstrap_weight':t['bootstrap_weight']})
                f.flush()
                print(f'[{variant}/s{seed}] step={step}/{steps} loss={info["loss"]:.4f}', flush=True)
            if step in snapshots:
                save_snapshot(ckpt.parent/'snapshots'/f'step{step:05d}.pt',policy, config_saved,step)
    save_snapshot(ckpt, policy, config_saved, steps)
    print('Training completed:', ckpt, flush=True)
    return ckpt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-index', type=int, required=True)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--smoke-steps', type=int, default=None,
                   help='1..10 steps; ALWAYS redirects to isolated smoke directories')
    args = p.parse_args(argv)
    jobs = tasks()
    if not 0 <= args.task_index < len(jobs): p.error(f'task index 0..{len(jobs)-1}')
    v,s=jobs[args.task_index]
    train_one(name(v,s),device=args.device,smoke_steps=args.smoke_steps)


if __name__ == '__main__':
    main()
