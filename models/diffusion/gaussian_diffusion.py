from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _extract(values: Tensor, timesteps: Tensor, target: Tensor) -> Tensor:
    out = values.gather(0, timesteps)
    return out.reshape(timesteps.shape[0], *((1,) * (target.ndim - 1)))


def _bounds(
    action_dim: int,
    action_low: Sequence[float] | np.ndarray | Tensor | None,
    action_high: Sequence[float] | np.ndarray | Tensor | None,
    action_limit: float | None,
) -> tuple[Tensor, Tensor]:
    if action_low is None or action_high is None:
        limit = 1.0 if action_limit is None else float(action_limit)
        low = torch.full((action_dim,), -limit, dtype=torch.float32)
        high = torch.full((action_dim,), limit, dtype=torch.float32)
    else:
        low = torch.as_tensor(action_low, dtype=torch.float32).reshape(action_dim)
        high = torch.as_tensor(action_high, dtype=torch.float32).reshape(action_dim)
    if not torch.all(high > low):
        raise ValueError("Every action upper bound must be greater than its lower bound.")
    return low, high


class GaussianDiffusionPolicy(nn.Module):
    """DDPM-style policy for bounded continuous actions.

    Diffusion runs in normalized action space [-1, 1], then samples are mapped
    back to the environment's real action bounds.

    Stage 3.5 also exposes ``sample_many`` and ``sample_mean``. These are useful
    diagnostics for separating two effects:
      1) whether the diffusion model covers the behavior-action distribution;
      2) whether injecting a fresh stochastic sample at every environment step
         hurts closed-loop control on a nearly deterministic task.
    """

    def __init__(
        self,
        denoiser: nn.Module,
        action_dim: int,
        num_steps: int = 16,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        action_limit: float | None = 1.0,
        action_low: Sequence[float] | np.ndarray | Tensor | None = None,
        action_high: Sequence[float] | np.ndarray | Tensor | None = None,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.action_dim = action_dim
        self.num_steps = num_steps

        low, high = _bounds(action_dim, action_low, action_high, action_limit)
        self.register_buffer("action_low", low, persistent=False)
        self.register_buffer("action_high", high, persistent=False)
        self.register_buffer("action_scale", (high - low) / 2.0, persistent=False)
        self.register_buffer("action_bias", (high + low) / 2.0, persistent=False)
        self.action_limit = float(torch.max(torch.maximum(low.abs(), high.abs())).item())

        betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))

    def normalize_action(self, action: Tensor) -> Tensor:
        return torch.clamp((action - self.action_bias) / self.action_scale, -1.0, 1.0)

    def denormalize_action(self, normalized_action: Tensor) -> Tensor:
        action = normalized_action * self.action_scale + self.action_bias
        return torch.maximum(torch.minimum(action, self.action_high), self.action_low)

    def q_sample(self, clean_action: Tensor, timesteps: Tensor, noise: Tensor) -> Tensor:
        return (
            _extract(self.sqrt_alpha_bars, timesteps, clean_action) * clean_action
            + _extract(self.sqrt_one_minus_alpha_bars, timesteps, clean_action) * noise
        )

    def training_loss(self, condition: Tensor, clean_action: Tensor) -> Tensor:
        normalized_action = self.normalize_action(clean_action)
        batch_size = normalized_action.shape[0]
        timesteps = torch.randint(
            0, self.num_steps, (batch_size,), device=normalized_action.device
        )
        noise = torch.randn_like(normalized_action)
        noisy_action = self.q_sample(normalized_action, timesteps, noise)
        predicted_noise = self.denoiser(noisy_action, timesteps, condition)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample(self, condition: Tensor) -> Tensor:
        """Draw one stochastic DDPM action sample for every condition."""

        batch_size = condition.shape[0]
        action = torch.randn(batch_size, self.action_dim, device=condition.device)

        for step in reversed(range(self.num_steps)):
            timesteps = torch.full(
                (batch_size,), step, device=condition.device, dtype=torch.long
            )
            beta_t = _extract(self.betas, timesteps, action)
            alpha_t = _extract(self.alphas, timesteps, action)
            alpha_bar_t = _extract(self.alpha_bars, timesteps, action)

            predicted_noise = self.denoiser(action, timesteps, condition)
            mean = action - beta_t * predicted_noise / torch.sqrt(1.0 - alpha_bar_t)
            mean = mean / torch.sqrt(alpha_t)

            if step > 0:
                action = mean + torch.sqrt(beta_t) * torch.randn_like(action)
            else:
                action = mean

        normalized_action = torch.clamp(action, -1.0, 1.0)
        return self.denormalize_action(normalized_action)

    @torch.no_grad()
    def sample_many(self, condition: Tensor, num_samples: int = 8) -> Tensor:
        """Return K stochastic samples per condition with shape [B, K, action_dim]."""

        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        batch_size = condition.shape[0]
        repeated_condition = condition.repeat_interleave(num_samples, dim=0)
        samples = self.sample(repeated_condition)
        return samples.reshape(batch_size, num_samples, self.action_dim)

    @torch.no_grad()
    def sample_mean(self, condition: Tensor, num_samples: int = 8) -> Tensor:
        """Average K diffusion samples in action space.

        This is a diagnostic control policy, not a new training objective. On a
        nearly deterministic behavior dataset, it approximates the conditional
        action mean and reveals whether stochastic sampling itself is responsible
        for a large part of the closed-loop performance gap.
        """

        return self.sample_many(condition, num_samples=num_samples).mean(dim=1)
