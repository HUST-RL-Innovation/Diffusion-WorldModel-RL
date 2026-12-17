"""World-model-regularized, Q-guided differentiable DDPM policy objective."""
from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F
from models.diffusion import GaussianDiffusionPolicy
from models.stage5.ensemble import ResidualWorldModelEnsemble


def differentiable_ddim(policy: GaussianDiffusionPolicy, obs: Tensor,
                        noise: Tensor | None = None) -> Tensor:
    """Deterministic DDIM-eta=0 reverse chain, retaining denoiser gradients.

    Uses smooth tanh x_0 projection instead of an in-place clamp. x_T is freshly
    sampled per batch; this is a differentiable approximate policy sampler, not
    a reparameterization of the ancestral DDPM sampling distribution.
    """
    action = torch.randn((obs.shape[0], policy.action_dim), device=obs.device,
                         dtype=obs.dtype) if noise is None else noise
    if action.shape != (obs.shape[0], policy.action_dim):
        raise ValueError("Invalid initial DDIM noise shape")
    for step in reversed(range(policy.num_steps)):
        t = torch.full((obs.shape[0],), step, dtype=torch.long, device=obs.device)
        eps = policy.denoiser(action, t, obs)
        ab = policy.alpha_bars[step]
        clean = (action - (1.0 - ab).sqrt() * eps) / ab.sqrt()
        clean = clean.tanh()
        if step:
            prev = policy.alpha_bars[step - 1]
            action = prev.sqrt() * clean + (1.0 - prev).sqrt() * eps
        else:
            action = clean
    return policy.denormalize_action(action)



def differentiable_ddpm(policy: GaussianDiffusionPolicy, obs: Tensor,
                        initial_noise: Tensor | None = None) -> Tensor:
    """Reparameterized ancestral DDPM sampler, matching GaussianDiffusionPolicy.sample.

    Random noise is independent of parameters, so gradients propagate through
    the entire reverse denoising chain and through the final action clip. This
    is intentionally the *same forward sampling distribution* as the existing
    Stage3 DDPM policy, not the approximate Stage5 tanh-DDIM path.

    Note: torch.clamp has zero gradients beyond bounds; if actions saturate
    heavily, diagnose it rather than claiming the objective is well optimized.
    """
    action = (torch.randn(obs.shape[0], policy.action_dim, device=obs.device,
                          dtype=obs.dtype) if initial_noise is None else initial_noise)
    if action.shape != (obs.shape[0], policy.action_dim):
        raise ValueError('initial_noise must have shape [batch, action_dim]')
    for step in reversed(range(policy.num_steps)):
        t = torch.full((obs.shape[0],), step, device=obs.device, dtype=torch.long)
        beta_t = policy.betas[step]
        alpha_t = policy.alphas[step]
        alpha_bar_t = policy.alpha_bars[step]
        eps = policy.denoiser(action, t, obs)
        mean = (action - beta_t * eps / torch.sqrt(1.0 - alpha_bar_t)) / torch.sqrt(alpha_t)
        if step > 0:
            action = mean + torch.sqrt(beta_t) * torch.randn_like(action)
        else:
            action = mean
    return policy.denormalize_action(action.clamp(-1.0, 1.0))

def imagined_value(obs: Tensor, act: Tensor, world: ResidualWorldModelEnsemble,
                   critic, gamma: float, horizon: int, uncertainty_weight: float = 1.0,
                   bootstrap_weight: float = 1.0,
                   q_gap_penalty: float = 0.0) -> tuple[Tensor, Tensor]:
    """Differentiable short-horizon imagined return with a frozen SAC actor/critic.

    Subsequent model actions come from deterministic SAC actor; the first is the
    differentiable diffusion action. No true termination is inferred by model.
    Horizon should remain small (1-3) and results must be evaluated in real env.
    """
    if horizon < 1 or horizon > 5:
        raise ValueError("Horizon must be 1..5 to control compounding model bias")
    total = torch.zeros(obs.shape[0], device=obs.device)
    total_unc = torch.zeros_like(total)
    state = obs
    action = act
    alive = torch.ones(obs.shape[0], device=obs.device)
    for t in range(horizon):
        if getattr(world, "predict_done", False):
            state, reward, disagreement, p_done = world.predict_with_done(state, action)
        else:
            state, reward, disagreement = world.predict(state, action)
            p_done = None
        total = total + alive * gamma ** t * (reward - uncertainty_weight * disagreement)
        total_unc = total_unc + disagreement.detach()
        if p_done is not None:
            # p_done is the probability that the transition from this state
            # terminates; later rewards and the terminal bootstrap are weighted
            # by the probability of still being alive.
            alive = alive * (1.0 - p_done)
        if t + 1 < horizon:
            action, _ = critic.actor.sample(state, deterministic=True, with_logprob=False)
    if bootstrap_weight:
        final_action, _ = critic.actor.sample(state, deterministic=True, with_logprob=False)
        q1, q2 = critic.q1(state, final_action), critic.q2(state, final_action)
        tail_q = torch.minimum(q1, q2) - q_gap_penalty * (q1 - q2).abs()
        total = total + alive * gamma ** horizon * bootstrap_weight * tail_q
    return total, total_unc / horizon


def diffusion_rl_loss(policy: GaussianDiffusionPolicy, obs: Tensor, data_act: Tensor,
                      world: ResidualWorldModelEnsemble, teacher,
                      gamma: float = 0.99, horizon: int = 2,
                      bc_weight: float = 1.0, q_weight: float = 0.25,
                      imagined_weight: float = 0.1,
                      anchor_weight: float = 0.5,
                      uncertainty_weight: float = 1.0) -> tuple[Tensor, dict]:
    if min(bc_weight, q_weight, imagined_weight, anchor_weight, uncertainty_weight) < 0:
        raise ValueError("Objective weights must be nonnegative")
    bc = policy.training_loss(obs, data_act)
    actions = differentiable_ddpm(policy, obs)
    # Critic/world parameters are frozen, but inputs are not detached.
    q = torch.minimum(teacher.q1(obs, actions), teacher.q2(obs, actions))
    scale = q.detach().std(unbiased=False).clamp_min(1.0)
    q_loss = -q.mean() / scale
    imagined, disagreement = imagined_value(
        obs, actions, world, teacher, gamma=gamma, horizon=horizon,
        uncertainty_weight=uncertainty_weight)
    imagined_scale = imagined.detach().std(unbiased=False).clamp_min(1.0)
    imagined_loss = -imagined.mean() / imagined_scale
    with torch.no_grad():
        teacher_actions, _ = teacher.actor.sample(obs, deterministic=True, with_logprob=False)
    anchor = F.mse_loss((actions - teacher_actions) / policy.action_scale,
                        torch.zeros_like(actions))
    loss = (bc_weight * bc + q_weight * q_loss + imagined_weight * imagined_loss
            + anchor_weight * anchor)
    return loss, {
        "loss": float(loss.detach()), "bc": float(bc.detach()),
        "q_loss": float(q_loss.detach()), "imagined_loss": float(imagined_loss.detach()),
        "anchor": float(anchor.detach()), "q_mean": float(q.detach().mean()),
        "imagined_return": float(imagined.detach().mean()),
        "model_disagreement": float(disagreement.detach().mean())
    }
