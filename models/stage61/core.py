"""Stage6.1 stable updates; no changes to Stage5/Stage6 modules."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from models.hybrid.agent import HybridSACAgent
from models.stage5.policy import differentiable_ddpm, differentiable_ddim, imagined_value
from models.stage6.core import world_update

VARIANTS = ('frozen', 'diffusion_only', 'world_diffusion', 'conservative_full')


def validate(cfg):
    c = cfg['stage61']
    if c['variant'] not in VARIANTS:
        raise ValueError(f'Unknown variant: {c["variant"]}')
    for k in ('online_steps', 'offline_updates', 'batch_size', 'min_online_before_update',
              'online_buffer_capacity', 'eval_every', 'dev_episodes',
              'sac_updates_per_step', 'diffusion_updates_per_step', 'sac_update_interval',
              'diffusion_update_interval', 'world_update_interval',
              'world_updates_per_interval'):
        if isinstance(c.get(k), bool) or not isinstance(c.get(k), int) or c[k] < 0:
            raise ValueError(f'stage61.{k} must be nonnegative integer')
    for k in ('batch_size', 'online_buffer_capacity', 'eval_every', 'dev_episodes',
              'sac_update_interval', 'diffusion_update_interval'):
        if c[k] < 1: raise ValueError(f'{k} must be positive')
    if c['world_updates_per_interval'] and not c['world_update_interval']:
        raise ValueError('world_update_interval must be >0')
    for k in ('offline_fraction', 'offline_fraction_world', 'policy_lr', 'world_lr',
              'sac_actor_lr', 'sac_critic_lr', 'sac_alpha_lr', 'sac_bc_weight',
              'sac_cql_weight', 'sac_reference_weight', 'sac_actor_q_weight',
              'diff_reference_weight'):
        v = float(c[k])
        if not math.isfinite(v) or v < 0: raise ValueError(f'{k} must be finite, nonnegative')
    for k in ('offline_fraction', 'offline_fraction_world'):
        if float(c[k]) > 1: raise ValueError(f'{k} must be <=1')
    for k in ('policy_lr', 'world_lr', 'sac_actor_lr', 'sac_critic_lr', 'sac_alpha_lr'):
        if float(c[k]) <= 0: raise ValueError(f'{k} must be positive')
    if c['online_steps'] == 0 and c['offline_updates'] == 0:
        raise ValueError('No updates or interactions requested')
    if c['conservative_samples'] < 1: raise ValueError('conservative_samples must be >0')
    if c['collection_policy'] not in ('diffusion', 'sac', 'frozen_diffusion'):
        raise ValueError('Unsupported collection_policy')
    if c['dev_seed'] <= 0 or cfg['evaluation']['seed'] <= 0:
        raise ValueError('Invalid evaluation seed')
    ds = set(range(c['dev_seed'], c['dev_seed']+c['dev_episodes']))
    fs = set(range(int(cfg['evaluation']['seed']), int(cfg['evaluation']['seed'])+int(cfg['evaluation']['episodes'])))
    if ds.intersection(fs): raise ValueError('Development and final evaluation seeds overlap')
    outputs = [cfg['output_dir'], c['outputs']['sac'], c['outputs']['world_model'],
               c['outputs']['diffusion'], c['outputs']['warm_diffusion']]
    if len(set(outputs)) != len(outputs): raise ValueError('Duplicate outputs')
    inputs = [cfg[k]['checkpoint'] for k in ('sac','world_model','diffusion')]
    if set(outputs).intersection(inputs): raise ValueError('Output overwrites input')


def build_hybrid_from_checkpoint(sac, checkpoint, c, device):
    """Reconstruct same actor/critics, but use Stage4 regularized updater with explicit low LRs."""
    training = checkpoint.get('config', {}).get('training', {})
    hybrid = HybridSACAgent(
        obs_dim=sac.obs_dim, action_dim=sac.action_dim,
        action_low=sac.actor.action_low.detach().cpu().numpy(),
        action_high=sac.actor.action_high.detach().cpu().numpy(),
        hidden_dim=sac.hidden_dim, gamma=sac.gamma, tau=sac.tau,
        actor_lr=float(c['sac_actor_lr']), critic_lr=float(c['sac_critic_lr']),
        alpha_lr=float(c['sac_alpha_lr']), init_alpha=float(sac.alpha.detach()),
        autotune_alpha=sac.autotune_alpha,
        target_entropy=sac.target_entropy, device=device)
    hybrid.load_checkpoint_state(checkpoint)
    hybrid.train()
    return hybrid


def conservative_sac_step(sac, frozen_teacher, batch, c):
    """Frozen reference actor; no moving anchor and no optimizer-state carryover."""
    result = sac.update_hybrid(
        batch, bc_weight=float(c['sac_bc_weight']),
        conservative_weight=float(c['sac_cql_weight']),
        conservative_samples=int(c['conservative_samples']),
        normalized_actor_q=bool(c['sac_normalized_q']),
        actor_q_weight=float(c['sac_actor_q_weight']),
        freeze_actor=bool(c['sac_freeze_actor']),
        reference_actor=frozen_teacher.actor,
        reference_weight=float(c['sac_reference_weight']))
    if any(not math.isfinite(float(v)) for k,v in result.items() if k not in ('actor_frozen',)):
        raise FloatingPointError('Nonfinite SAC diagnostics')
    return result


def stable_diffusion_step(policy, frozen_policy, world, frozen_teacher, batch, optimizer, cfg):
    """Use fixed SAC for Q/imagine, fixed diffusion for action reference.

    Action reference employs same DDIM noise for old/new policies. Q uses matching
    Stage5 differentiable ancestral DDPM path; the two objectives are not identical.
    """
    c = cfg['stage61']; t = cfg['diffusion']['training']
    obs, data_actions = batch['obs'], batch['actions']
    world_params = list(world.parameters())
    prev = [p.requires_grad for p in world_params]
    for p in world_params: p.requires_grad_(False)
    try:
        bc = policy.training_loss(obs, data_actions)
        need_q = float(t['q_weight']) > 0
        need_imagine = float(t['imagined_weight']) > 0
        if need_q or need_imagine:
            actions = differentiable_ddpm(policy, obs)
        else:
            actions = None
        q_loss = torch.zeros((),device=obs.device)
        imagined_loss = torch.zeros((),device=obs.device)
        q_mean = torch.zeros((),device=obs.device)
        uncertainty = torch.zeros((),device=obs.device)
        teacher_anchor = torch.zeros((),device=obs.device)
        if need_q or need_imagine:
            with torch.no_grad():
                teacher_act, _ = frozen_teacher.actor.sample(obs, deterministic=True, with_logprob=False)
            teacher_anchor = F.mse_loss((actions-teacher_act)/policy.action_scale,
                                        torch.zeros_like(actions))
            if need_q:
                q = torch.minimum(frozen_teacher.q1(obs, actions), frozen_teacher.q2(obs,actions))
                q_mean = q.detach().mean()
                q_loss = -q.mean()/q.detach().std(unbiased=False).clamp_min(1.)
            if need_imagine:
                im, uncertainty = imagined_value(
                    obs, actions, world, frozen_teacher,
                    gamma=float(cfg['sac'].get('gamma',.99)),
                    horizon=int(t['imagination_horizon']),
                    uncertainty_weight=float(t['uncertainty_weight']),
                    bootstrap_weight=float(t.get('bootstrap_weight',1.)))
                imagined_loss = -im.mean()/im.detach().std(unbiased=False).clamp_min(1.)
        ref_noise = torch.randn(obs.size(0), policy.action_dim, device=obs.device)
        ref_action = differentiable_ddim(policy, obs, noise=ref_noise)
        with torch.no_grad():
            old_action = differentiable_ddim(frozen_policy, obs, noise=ref_noise)
        fixed_anchor = F.mse_loss((ref_action - old_action)/policy.action_scale,
                                  torch.zeros_like(ref_action))
        loss = (float(t['bc_weight'])*bc + float(t['q_weight'])*q_loss +
                float(t['imagined_weight'])*imagined_loss +
                float(t['anchor_weight'])*teacher_anchor +
                float(c['diff_reference_weight'])*fixed_anchor)
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite diffusion loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(policy.parameters(),float(t.get('clip_grad',5.)))
        optimizer.step()
        return {'diff_loss':float(loss.detach()),'bc':float(bc.detach()),
                'q_loss':float(q_loss.detach()),'imagined_loss':float(imagined_loss.detach()),
                'q_mean':float(q_mean),'uncertainty':float(uncertainty.detach().mean()),
                'teacher_anchor':float(teacher_anchor.detach()),
                'fixed_diff_anchor':float(fixed_anchor.detach()), 'diff_grad':float(grad)}
    finally:
        for p, old in zip(world_params,prev): p.requires_grad_(old)


def freeze(net):
    net.eval()
    for p in net.parameters():p.requires_grad_(False)
    return net
