"""Train a Q-guided diffusion actor against frozen SAC Q and imagined model returns."""
from __future__ import annotations
import argparse
import csv
import random
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble, diffusion_rl_loss
from utils import load_config, load_transition_batch
from utils.checkpoint import load_torch_checkpoint


def build_policy(cfg, dims, device):
    obs_dim, action_dim, low, high = dims
    pc = cfg['diffusion']
    denoiser = ConditionalMLPDenoiser(action_dim, obs_dim, hidden_dim=int(pc['hidden_dim']),
                                     time_dim=int(pc['time_dim']))
    return GaussianDiffusionPolicy(denoiser, action_dim, num_steps=int(pc['steps']),
                                   action_low=low, action_high=high).to(device)


def load_bc_weights(policy, path, device):
    """Only load compatible observation-conditioned Stage3 DDPM checkpoints."""
    ckpt = load_torch_checkpoint(path, map_location=device)
    if ckpt.get('condition_type') != 'obs':
        raise ValueError(f'{path}: Stage5 requires condition_type=obs, not latent')
    if int(ckpt['action_dim']) != policy.action_dim or int(ckpt['condition_dim']) != policy.denoiser.condition_dim:
        raise ValueError(f'{path}: incompatible observation/action dimensions')
    policy.load_state_dict(ckpt['policy_state_dict'], strict=True)
    return ckpt


def load_trained_policy(path, cfg, teacher, device):
    ckpt = load_torch_checkpoint(path, map_location=device)
    policy = build_policy(ckpt['config'], (teacher.obs_dim, teacher.action_dim,
                    teacher.actor.action_low.detach().cpu().numpy(),
                    teacher.actor.action_high.detach().cpu().numpy()), device)
    policy.load_state_dict(ckpt['policy_state_dict'])
    policy.eval()
    return policy


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/stage5_pendulum.yaml')
    p.add_argument('--steps', type=int, help='RL fine-tuning gradient steps override')
    p.add_argument('--device', default='cpu')
    p.add_argument('--fail-if-exists', action='store_true',
                   help='Protect existing checkpoint and diffusion log (Stage5.1 runs)')
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    out = ROOT / cfg['diffusion']['checkpoint']
    log = ROOT / cfg['output_dir'] / 'diffusion_training.csv'
    if args.fail_if_exists and (out.exists() or log.exists()):
        raise FileExistsError(f'Refusing to replace checkpoint/log: {out} / {log}')
    torch.set_num_threads(int(cfg.get('torch_threads', 1)))
    seed = int(cfg.get('seed', 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device)
    data = load_transition_batch(ROOT / cfg['data']['train'])
    critic_path = ROOT / cfg['sac']['checkpoint']
    if not critic_path.exists():
        raise FileNotFoundError(f'SAC teacher checkpoint absent: {critic_path}')
    teacher, _ = build_sac_agent_from_checkpoint(critic_path, device=device)
    for parameter in teacher.parameters(): parameter.requires_grad_(False)
    teacher.eval()
    world = ResidualWorldModelEnsemble.from_checkpoint(ROOT / cfg['world_model']['checkpoint'], device=device)
    if (teacher.obs_dim, teacher.action_dim) != (world.obs_dim, world.action_dim):
        raise ValueError('World model and teacher dimensions differ')
    low = teacher.actor.action_low.detach().cpu().numpy()
    high = teacher.actor.action_high.detach().cpu().numpy()
    policy = build_policy(cfg, (teacher.obs_dim, teacher.action_dim, low, high), device)
    init_path = ROOT / cfg['diffusion']['initial_checkpoint']
    if not init_path.exists():
        raise FileNotFoundError(f'Initial Stage3 Diffusion BC not found: {init_path}. '
                                'Run scripts/train_policy.py --config configs/diffusion_pendulum.yaml first.')
    load_bc_weights(policy, init_path, device)
    train = cfg['diffusion']['training']
    opt = torch.optim.Adam(policy.parameters(), lr=float(train['lr']))
    obs = torch.as_tensor(data.obs, dtype=torch.float32, device=device)
    act = torch.as_tensor(data.actions, dtype=torch.float32, device=device)
    if obs.shape[-1] != teacher.obs_dim or act.shape[-1] != teacher.action_dim:
        raise ValueError('Offline dataset dimensions differ from teacher')
    steps = int(args.steps if args.steps is not None else train['steps'])
    if steps < 1: raise ValueError('steps must be positive')
    log.parent.mkdir(parents=True, exist_ok=True)
    fields = ['step','loss','bc','q_loss','imagined_loss','anchor','q_mean','imagined_return','model_disagreement']
    print(f'[diffusion] teacher={critic_path}, world={cfg["world_model"]["checkpoint"]}, BC={init_path}')
    with log.open('x' if args.fail_if_exists else 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for step in range(1, steps+1):
            ids = rng.integers(0, len(data), size=int(train['batch_size']))
            indices = torch.as_tensor(ids, device=device)
            loss, info = diffusion_rl_loss(policy, obs[indices], act[indices], world, teacher,
                gamma=float(cfg['sac'].get('gamma', 0.99)),
                horizon=int(train['imagination_horizon']),
                bc_weight=float(train['bc_weight']), q_weight=float(train['q_weight']),
                imagined_weight=float(train['imagined_weight']),
                anchor_weight=float(train['anchor_weight']),
                uncertainty_weight=float(train['uncertainty_weight']))
            if not torch.isfinite(loss): raise FloatingPointError(f'Non-finite loss at step {step}')
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), float(train.get('clip_grad', 5.0)))
            opt.step()
            if step == 1 or step % int(train['log_every']) == 0 or step == steps:
                writer.writerow({'step':step, **info}); f.flush()
                print(f'[diffusion] step={step}/{steps} loss={info["loss"]:.4f} '
                      f'BC={info["bc"]:.4f} Q={info["q_mean"]:.3f} '
                      f'imagined={info["imagined_return"]:.3f}', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'policy_state_dict':policy.state_dict(), 'config':cfg,
                'condition_type':'obs', 'obs_dim':teacher.obs_dim,
                'condition_dim':teacher.obs_dim, 'action_dim':teacher.action_dim,
                'action_low':low, 'action_high':high, 'step':steps,
                'world_model_checkpoint':cfg['world_model']['checkpoint'],
                'sac_checkpoint':cfg['sac']['checkpoint'],
                'init_bc_checkpoint':cfg['diffusion']['initial_checkpoint']}, out)
    print(f'[diffusion] saved={out}')

if __name__ == '__main__':
    main()
