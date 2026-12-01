"""Short-horizon model predictive action ranking, with SAC or diffusion proposals."""
from __future__ import annotations
import numpy as np
import torch
from torch import Tensor
from models.diffusion import GaussianDiffusionPolicy
from models.stage5.ensemble import ResidualWorldModelEnsemble
from models.stage5.policy import imagined_value, differentiable_ddim


class WorldModelPlanner:
    def __init__(self, world: ResidualWorldModelEnsemble, teacher, diffusion: GaussianDiffusionPolicy | None,
                 *, candidates: int = 16, horizon: int = 2, gamma: float = 0.99,
                 uncertainty_weight: float = 1.0, source: str = "diffusion",
                 sac_noise: float = 0.25, sampler: str = "ddim",
                 score_mode: str = "world_full", trust_radius: float | None = None,
                 bootstrap_weight: float = 1.0, q_gap_penalty: float = 0.0):
        if candidates < 1:
            raise ValueError("candidates must be >= 1")
        if source not in {"diffusion", "sac"}:
            raise ValueError("source must be diffusion or sac")
        if source == "diffusion" and diffusion is None:
            raise ValueError("Diffusion proposals require diffusion policy")
        self.world, self.teacher, self.diffusion = world, teacher, diffusion
        self.candidates, self.horizon = candidates, horizon
        self.gamma, self.uncertainty_weight = gamma, uncertainty_weight
        if sampler not in {"ddim", "ddpm"}:
            raise ValueError("sampler must be ddim or ddpm")
        if score_mode not in {"world_full", "first", "q_only", "reward_only"}:
            raise ValueError("score_mode must be world_full, first, q_only or reward_only")
        self.source, self.sac_noise, self.sampler = source, sac_noise, sampler
        self.score_mode = score_mode
        # The first diffusion candidate is always a valid fallback.
        # None preserves the original unrestricted ranking behavior.
        if trust_radius is not None:
            trust_radius = float(trust_radius)
            if not np.isfinite(trust_radius) or trust_radius < 0:
                raise ValueError("trust_radius must be finite and non-negative")
        self.trust_radius = trust_radius
        bootstrap_weight = float(bootstrap_weight)
        if not np.isfinite(bootstrap_weight) or bootstrap_weight < 0:
            raise ValueError("bootstrap_weight must be finite and non-negative")
        self.bootstrap_weight = bootstrap_weight
        q_gap_penalty = float(q_gap_penalty)
        if not np.isfinite(q_gap_penalty) or q_gap_penalty < 0:
            raise ValueError("q_gap_penalty must be finite and non-negative")
        self.q_gap_penalty = q_gap_penalty

    @torch.no_grad()
    def propose(self, obs: Tensor) -> Tensor:
        batch = obs.shape[0]
        if self.source == "diffusion":
            if self.sampler == "ddpm":
                return self.diffusion.sample_many(obs, num_samples=self.candidates)
            all_obs = obs.repeat_interleave(self.candidates, dim=0)
            actions = differentiable_ddim(self.diffusion, all_obs)
            return actions.reshape(batch, self.candidates, -1)
        repeated = obs.repeat_interleave(self.candidates, dim=0)
        actions, _ = self.teacher.actor.sample(repeated, deterministic=True, with_logprob=False)
        actions = actions.reshape(batch, self.candidates, -1)
        low = self.teacher.actor.action_low
        high = self.teacher.actor.action_high
        noise = torch.randn_like(actions) * self.sac_noise * (high - low)
        # Candidate zero is exactly the teacher's deterministic action.
        noise[:, 0, :] = 0.0
        return (actions + noise).clamp(min=low, max=high)

    @torch.no_grad()
    def select(self, obs: Tensor) -> tuple[Tensor, dict]:
        if obs.ndim != 2:
            raise ValueError("Planner expects batch [B,obs_dim]")
        candidates = self.propose(obs)
        b, k, a = candidates.shape
        repeated_obs = obs[:, None, :].expand(-1, k, -1).reshape(b*k, -1)
        if self.score_mode == "first":
            # Negative control: same K-candidate generation, no scoring or ranking.
            # The first K>1 proposal need not share an exact RNG trace with K=1.
            return candidates[:, 0, :], {"predicted_score": 0.0, "uncertainty": 0.0,
                                          "selected_index_mean": 0.0}
        flat_actions = candidates.reshape(b*k, a)
        if self.score_mode == "q_only":
            # Critic-only: estimate Q(s,a) at the current state, no world rollout.
            values = torch.minimum(self.teacher.q1(repeated_obs, flat_actions),
                                   self.teacher.q2(repeated_obs, flat_actions)).reshape(-1)
            unc = torch.zeros_like(values)
        else:
            # Reward-only removes the frozen SAC terminal bootstrap, retaining
            # predicted immediate/multi-step reward and uncertainty penalty.
            values, unc = imagined_value(
                repeated_obs, flat_actions, self.world, self.teacher,
                self.gamma, self.horizon, self.uncertainty_weight,
                bootstrap_weight=0.0 if self.score_mode == "reward_only" else self.bootstrap_weight,
                q_gap_penalty=self.q_gap_penalty)
        scores = values.reshape(b, k)
        if self.trust_radius is not None:
            # Hard trust region around candidate 0; score candidate 0 normally.
            # Per-row fallback remains valid even when all alternatives are rejected.
            shift = (candidates - candidates[:, :1, :]).abs().amax(dim=-1)
            admissible = shift <= self.trust_radius + 1e-7
            admissible[:, 0] = True
            scores = scores.masked_fill(~admissible, -torch.inf)
        idx = scores.argmax(dim=-1)
        picked = candidates[torch.arange(b, device=obs.device), idx]
        return picked, {"predicted_score": scores.gather(1, idx[:, None]).mean().item(),
                        "uncertainty": unc.reshape(b, k).gather(1, idx[:, None]).mean().item(),
                        "selected_index_mean": idx.float().mean().item()}

    def act(self, obs: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(1, -1)
        action, _ = self.select(obs_t)
        return action[0].detach().cpu().numpy().astype(np.float32)
