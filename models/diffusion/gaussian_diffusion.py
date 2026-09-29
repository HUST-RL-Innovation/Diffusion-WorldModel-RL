from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _extract(values: Tensor, timesteps: Tensor, target: Tensor) -> Tensor:
    out = values.gather(0, timesteps)
    return out.reshape(timesteps.shape[0], *((1,) * (target.ndim - 1)))


class GaussianDiffusionPolicy(nn.Module):
    """DDPM-style policy for continuous actions."""

    def __init__(
        self,
        denoiser: nn.Module,
        action_dim: int,
        num_steps: int = 16,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        action_limit: float = 1.0,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.action_dim = action_dim
        self.num_steps = num_steps
        self.action_limit = action_limit

        betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))

    def q_sample(self, clean_action: Tensor, timesteps: Tensor, noise: Tensor) -> Tensor:
        return (
            _extract(self.sqrt_alpha_bars, timesteps, clean_action) * clean_action
            + _extract(self.sqrt_one_minus_alpha_bars, timesteps, clean_action) * noise
        )

    def training_loss(self, condition: Tensor, clean_action: Tensor) -> Tensor:
        batch_size = clean_action.shape[0]
        timesteps = torch.randint(
            0, self.num_steps, (batch_size,), device=clean_action.device
        )
        noise = torch.randn_like(clean_action)
        noisy_action = self.q_sample(clean_action, timesteps, noise)
        predicted_noise = self.denoiser(noisy_action, timesteps, condition)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample(self, condition: Tensor) -> Tensor:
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
            mean = (action - beta_t * predicted_noise / torch.sqrt(1.0 - alpha_bar_t))
            mean = mean / torch.sqrt(alpha_t)

            if step > 0:
                action = mean + torch.sqrt(beta_t) * torch.randn_like(action)
            else:
                action = mean

        return torch.clamp(action, -self.action_limit, self.action_limit)
