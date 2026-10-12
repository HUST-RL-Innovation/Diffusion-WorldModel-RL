"""Stage5.1 read-only, fixed-validation-batch gradient diagnostics.

Measures individual and weighted policy parameter gradients of the EXISTING
Stage5 objective. All four objective terms are evaluated counterfactually
irrespective of which weights were active in the recorded Stage5.1 training.

No optimizer steps, environment interactions, checkpoint writes, or changes to
existing evaluation seeds. Does not use the held-out evaluation trajectories.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stage5.policy import imagined_value
from models.stage5.ensemble import ResidualWorldModelEnsemble
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from scripts.stage5_train_diffusion import build_policy
from utils import load_config, load_transition_batch
from utils.checkpoint import load_torch_checkpoint


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def sample_with_clip_trace(policy, obs: Tensor) -> tuple[Tensor, Tensor]:
    """Stage5 differentiable DDPM distribution, with pre-clip trace.

    IMPORTANT: This must remain aligned with differentiable_ddpm() in
    models/stage5/policy.py. Regression test checks exact random-stream match.
    """
    action = torch.randn(obs.shape[0], policy.action_dim, device=obs.device,
                         dtype=obs.dtype)
    for step in reversed(range(policy.num_steps)):
        t = torch.full((obs.shape[0],), step, device=obs.device, dtype=torch.long)
        beta_t = policy.betas[step]
        alpha_t = policy.alphas[step]
        alpha_bar_t = policy.alpha_bars[step]
        eps = policy.denoiser(action, t, obs)
        mean = (action - beta_t * eps / torch.sqrt(1.0 - alpha_bar_t)) / torch.sqrt(alpha_t)
        if step:
            action = mean + torch.sqrt(beta_t) * torch.randn_like(action)
        else:
            action = mean
    raw = action
    return policy.denormalize_action(raw.clamp(-1.0, 1.0)), raw


def grad_vectors(loss: Tensor, parameters: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return tuple(torch.zeros_like(p) if g is None else g.detach() for p, g in zip(parameters, grads))


def grad_norm(grads: tuple[Tensor, ...]) -> float:
    value = sum((g.double().square().sum() for g in grads))
    return float(torch.sqrt(value).item())


def grad_cosine(a: tuple[Tensor, ...], b: tuple[Tensor, ...]) -> float | None:
    na, nb = grad_norm(a), grad_norm(b)
    if na < 1e-12 or nb < 1e-12:
        return None
    dot = sum((x.double() * y.double()).sum() for x, y in zip(a, b))
    return max(-1.0, min(1.0, float(dot.item() / (na * nb))))


def sample_corr(a: Tensor, b: Tensor) -> float | None:
    x, y = a.detach().double().flatten(), b.detach().double().flatten()
    x = x - x.mean()
    y = y - y.mean()
    den = (x.square().sum() * y.square().sum()).sqrt().item()
    return (float((x * y).sum().item() / den) if den >= 1e-12 else None)


def diagnostic_batch(policy, obs: Tensor, data_act: Tensor, world, teacher,
                     training: dict, gamma: float) -> dict[str, float | None]:
    """Read-only gradient decomposition on ONE deterministic seeded batch.

    All gradients have respect to *policy parameters*, NOT actions and NOT
    frozen world/critic parameters. Loss normalization matches Stage5 code.
    """
    params = tuple(p for p in policy.parameters() if p.requires_grad)
    bc = policy.training_loss(obs, data_act)
    actions, raw_action = sample_with_clip_trace(policy, obs)
    q = torch.minimum(teacher.q1(obs, actions), teacher.q2(obs, actions))
    q_loss = -q.mean() / q.detach().std(unbiased=False).clamp_min(1.0)
    full_return, disagreement = imagined_value(
        obs, actions, world, teacher,
        gamma=gamma, horizon=int(training['imagination_horizon']),
        uncertainty_weight=float(training['uncertainty_weight']),
        bootstrap_weight=1.0,
    )
    pure_model_return, _ = imagined_value(
        obs, actions, world, teacher,
        gamma=gamma, horizon=int(training['imagination_horizon']),
        uncertainty_weight=float(training['uncertainty_weight']),
        bootstrap_weight=0.0,
    )
    imagined_loss = -full_return.mean() / full_return.detach().std(unbiased=False).clamp_min(1.0)
    model_only_loss = -pure_model_return.mean() / pure_model_return.detach().std(unbiased=False).clamp_min(1.0)
    with torch.no_grad():
        teacher_action, _ = teacher.actor.sample(obs, deterministic=True, with_logprob=False)
    anchor = F.mse_loss((actions - teacher_action) / policy.action_scale,
                        torch.zeros_like(actions))
    # Stage5.1 follow-up may remove the terminal critic from Imagine.
    # The effective gradient must follow its *actual* training objective.
    bootstrap = float(training.get('bootstrap_weight', 1.0))
    if bootstrap not in (0.0, 1.0):
        raise ValueError('Gradient probe supports bootstrap_weight 0 or 1')
    effective_imagine = imagined_loss if bootstrap == 1.0 else model_only_loss
    losses = {'bc': bc, 'q': q_loss, 'imagine': effective_imagine,
              'full_imagine': imagined_loss,
              'model_only': model_only_loss, 'anchor': anchor}
    vectors = {key: grad_vectors(value, params) for key, value in losses.items()}
    weights = {'bc': float(training['bc_weight']),
               'q': float(training['q_weight']),
               'imagine': float(training['imagined_weight']),
               'anchor': float(training['anchor_weight'])}
    combined = tuple(sum((vectors[k][i] * weights[k] for k in weights),
                         torch.zeros_like(params[i])) for i in range(len(params)))
    tail = full_return.detach() - pure_model_return.detach()
    contribution = tail.abs() / (tail.abs() + pure_model_return.detach().abs() + 1e-8)
    result: dict[str, float | None] = {
        'bc_loss': float(bc.detach()), 'q_loss': float(q_loss.detach()),
        'imagine_loss': float(effective_imagine.detach()),
        'full_imagine_loss': float(imagined_loss.detach()),
        'imagine_bootstrap_weight': bootstrap,
        'model_only_loss': float(model_only_loss.detach()),
        'anchor_loss': float(anchor.detach()),
        'q_mean': float(q.detach().mean()),
        'imagined_return_mean': float(full_return.detach().mean()),
        'model_only_return_mean': float(pure_model_return.detach().mean()),
        'terminal_q_mean': float(tail.mean()),
        'terminal_q_abs_share_proxy': float(contribution.mean()),
        'model_disagreement': float(disagreement.detach().mean()),
        'clip_fraction': float((raw_action.detach().abs() > 1.0).float().mean()),
        'clip_sample_fraction': float((raw_action.detach().abs() > 1.0).any(dim=-1).float().mean()),
        'q_imagine_value_corr': sample_corr(q, full_return),
        'grad_cos_q_imagine': grad_cosine(vectors['q'], vectors['imagine']),
        'grad_cos_q_full_imagine': grad_cosine(vectors['q'], vectors['full_imagine']),
        'grad_cos_q_model_only': grad_cosine(vectors['q'], vectors['model_only']),
        'grad_cos_imagine_model_only': grad_cosine(vectors['imagine'], vectors['model_only']),
        'grad_norm_total_weighted': grad_norm(combined),
    }
    for k in losses:
        result[f'grad_norm_{k}'] = grad_norm(vectors[k])
        if k in weights:
            result[f'grad_norm_weighted_{k}'] = weights[k] * result[f'grad_norm_{k}']
            result[f'weight_{k}'] = weights[k]
    if not all(v is None or math.isfinite(v) for v in result.values()):
        raise FloatingPointError('Nonfinite diagnostic metric')
    return result


def run(argv=None) -> Path:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, help='Existing configs/stage51_<variant>_s<seed>.yaml')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--batches', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--probe-seed', type=int, default=13579,
                   help='Same probe seed is used for all variants per training seed')
    p.add_argument('--output-dir', type=Path, default=None)
    args = p.parse_args(argv)
    if args.batches < 1 or args.batch_size < 2:
        p.error('--batches>=1 and --batch-size>=2 required')
    cfg_path = (ROOT / args.config).resolve()
    if not cfg_path.is_relative_to(ROOT) or not cfg_path.is_file():
        raise ValueError('Config must be an existing file within project repository')
    cfg = load_config(cfg_path)
    meta = cfg.get('stage51')
    if not isinstance(meta, dict) or meta.get('variant') not in ('full','no_q','no_imagine','neither'):
        raise ValueError('Expected a Stage5.1 config with metadata; not a Stage5 source config')
    variant = meta['variant']
    seed = int(meta['training_seed'])
    if int(cfg['seed']) != seed:
        raise ValueError('Training seed mismatch')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('No CUDA available; submit using Slurm on an L40 node')
    device = torch.device(args.device)
    torch.set_num_threads(int(cfg.get('torch_threads', 1)))
    random.seed(args.probe_seed + seed)
    np.random.seed(args.probe_seed + seed)
    torch.manual_seed(args.probe_seed + seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(args.probe_seed + seed)

    target = args.output_dir or ROOT / f'runs/stage51/diagnostics/gradient/{variant}/s{seed}'
    target = target.resolve()
    # Restrict accidental overwrites; separate diagnostic output from training/eval.
    protected_dirs = [(ROOT / cfg['output_dir']).resolve(),
                      (ROOT / 'checkpoints').resolve(),
                      (ROOT / 'data').resolve()]
    if any(target == d or d.is_relative_to(target) or target.is_relative_to(d)
           for d in protected_dirs):
        raise ValueError('Diagnostic output must be separate from training data/results/checkpoints')
    detail_path = target / 'gradient_batches.csv'
    summary_path = target / 'gradient_summary.json'
    if detail_path.exists() or summary_path.exists():
        raise FileExistsError(f'Diagnostic output exists: {target}; do not overwrite')

    paths = {k: (ROOT / v).resolve() for k, v in {
        'teacher': cfg['sac']['checkpoint'],
        'world': cfg['world_model']['checkpoint'],
        'diffusion_policy': cfg['diffusion']['checkpoint'],
        'val_dataset': cfg['data']['val'],
    }.items()}
    for k, file in paths.items():
        if not file.is_file():
            raise FileNotFoundError(f'Missing {k}: {file}')
    teacher, _ = build_sac_agent_from_checkpoint(paths['teacher'], device=device)
    world = ResidualWorldModelEnsemble.from_checkpoint(paths['world'], device=device)
    for module in (teacher, world):
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)
    bounds = (teacher.obs_dim, teacher.action_dim,
              teacher.actor.action_low.detach().cpu().numpy(),
              teacher.actor.action_high.detach().cpu().numpy())
    policy = build_policy(cfg, bounds, device)
    ckpt = load_torch_checkpoint(paths['diffusion_policy'], map_location=device)
    if ckpt.get('condition_type') != 'obs' or int(ckpt['action_dim']) != teacher.action_dim:
        raise ValueError('Incompatible policy checkpoint')
    policy.load_state_dict(ckpt['policy_state_dict'], strict=True)
    policy.eval()
    data = load_transition_batch(paths['val_dataset'])
    obs_all = torch.as_tensor(data.obs, dtype=torch.float32, device=device)
    action_all = torch.as_tensor(data.actions, dtype=torch.float32, device=device)
    if (obs_all.shape[1], action_all.shape[1]) != (teacher.obs_dim, teacher.action_dim):
        raise ValueError('Validation data and teacher dimensions differ')
    rng = np.random.default_rng(args.probe_seed + seed)
    records = []
    for batch_no in range(args.batches):
        inds = rng.integers(0, len(data), size=args.batch_size)
        with torch.enable_grad():
            stats = diagnostic_batch(policy, obs_all[inds], action_all[inds], world, teacher,
                                     cfg['diffusion']['training'], float(cfg['sac']['gamma']))
        records.append({'batch': batch_no, **stats})
        print(f'[gradient] {variant} seed={seed} {batch_no + 1}/{args.batches} '
              f'cos(Q,Imagine)={stats["grad_cos_q_imagine"]} '
              f'clip={stats["clip_fraction"]:.3f}', flush=True)
    # Per-batch means are descriptive diagnostics, not significance estimates.
    keys = [k for k in records[0] if k != 'batch']
    summary = {k: (sum(float(r[k]) for r in records if r[k] is not None) /
                   sum(r[k] is not None for r in records) if any(r[k] is not None for r in records)
                   else None) for k in keys}
    summary.update({
        'variant': variant, 'training_seed': seed, 'probe_seed': args.probe_seed,
        'dataset_split': 'val', 'batches': args.batches, 'batch_size': args.batch_size,
        'config': str(cfg_path.relative_to(ROOT)),
        'file_sha256': {k: file_hash(v) for k, v in paths.items()},
        'important_note': ('All individual gradient norms are computed counterfactually, '
                           'even for weights set to zero; grad_norm_weighted_* denotes '
                           'their contribution to the actual Stage5.1 objective. '
                           'Gradient measurements do not establish causal impact on return.'),
    })
    target.mkdir(parents=True, exist_ok=True)
    with detail_path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    with summary_path.open('x', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(f'[gradient] saved {summary_path}', flush=True)
    return summary_path


if __name__ == '__main__':
    run()
