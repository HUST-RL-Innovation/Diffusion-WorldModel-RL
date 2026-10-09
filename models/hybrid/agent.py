"""SAC with optional offline behavior cloning and conservative critic penalty.

This is an engineering baseline for offline pretraining + online fine-tuning,
not a faithful reproduction of any particular published CQL implementation.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from models.sac.agent import SACAgent


class HybridSACAgent(SACAgent):
    def behavior_pretrain(self, batch: dict[str, Tensor]) -> float:
        """Fit the deterministic actor output before bootstrapped Q learning."""
        obs, actions = batch["obs"], batch["actions"]
        pred, _ = self.actor.sample(obs, deterministic=True, with_logprob=False)
        scale = self.actor.action_scale.clamp_min(1e-6)
        loss = F.mse_loss((pred - self.actor.action_bias) / scale,
                          (actions - self.actor.action_bias) / scale)
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.actor_optimizer.step()
        return float(loss.detach().item())

    def _conservative_penalty(self, obs: Tensor, data_actions: Tensor,
                              n_actions: int) -> tuple[Tensor, Tensor]:
        """Simple CQL-inspired conservative regularizer on OOD actions.

        Compare Q on dataset actions against log-mean-exp Q for random and
        actor-proposed actions. All proposals are detached from the actor;
        this term updates only the critics.
        """
        batch_size, action_dim = data_actions.shape
        obs_rep = obs.repeat_interleave(n_actions, dim=0)
        low = self.actor.action_low
        high = self.actor.action_high
        random_actions = low + (high - low) * torch.rand(
            (batch_size * n_actions, action_dim), device=obs.device
        )
        with torch.no_grad():
            policy_actions, _ = self.actor.sample(obs_rep, with_logprob=False)

        def penalty(q_net):
            q_random = q_net(obs_rep, random_actions).reshape(batch_size, n_actions)
            q_actor = q_net(obs_rep, policy_actions).reshape(batch_size, n_actions)
            q_cat = torch.cat([q_random, q_actor], dim=1)
            # logmeanexp remains finite on large negative Pendulum Q values.
            logmean_q = torch.logsumexp(q_cat, dim=1) - np.log(2 * n_actions)
            return (logmean_q - q_net(obs, data_actions)).mean()

        return penalty(self.q1), penalty(self.q2)

    def update_hybrid(self, batch: dict[str, Tensor], *, bc_weight: float,
                      conservative_weight: float, conservative_samples: int = 4,
                      normalized_actor_q: bool = False,
                      actor_q_weight: float = 1.0,
                      freeze_actor: bool = False,
                      reference_actor=None,
                      reference_weight: float = 0.0
                      ) -> dict[str, float]:
        """An offline-regularized SAC update. Coefficients may decay online."""
        if (bc_weight < 0 or conservative_weight < 0 or
                conservative_samples < 1 or actor_q_weight < 0 or reference_weight < 0):
            raise ValueError("Regularization weights must be nonnegative and samples >= 1")
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"].reshape(-1)
        next_obs = batch["next_obs"]
        # IMPORTANT: exclude time-limit truncation from terminal mask.
        terminals = batch["terminals"].reshape(-1)

        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_obs)
            next_q = torch.minimum(self.target_q1(next_obs, next_actions),
                                   self.target_q2(next_obs, next_actions))
            target = rewards + self.gamma * (1 - terminals) * (
                next_q - self.alpha.detach() * next_log_prob
            )
        q1_loss = F.mse_loss(self.q1(obs, actions), target)
        q2_loss = F.mse_loss(self.q2(obs, actions), target)
        cql1 = torch.zeros((), device=self.device)
        cql2 = torch.zeros((), device=self.device)
        if conservative_weight > 0:
            cql1, cql2 = self._conservative_penalty(
                obs, actions, conservative_samples
            )
        critic_loss = q1_loss + q2_loss + conservative_weight * (cql1 + cql2)
        self.q_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.q_optimizer.step()

        # Stage4.2 option: during critic-only adaptation, do not update actor
        # or alpha. This is an intervention; default Stage4.1 remains unchanged.
        critic_params = list(self.q1.parameters()) + list(self.q2.parameters())
        with torch.no_grad():
            dataset_q = torch.minimum(self.q1(obs, actions), self.q2(obs, actions))
            current_action, _ = self.actor.sample(obs, deterministic=True, with_logprob=False)
            current_q = torch.minimum(self.q1(obs, current_action), self.q2(obs, current_action))
            q_scale = (1.0 / dataset_q.abs().mean().clamp_min(1.0)
                       if normalized_actor_q else torch.ones((), device=self.device))
        effective_q_weight = actor_q_weight * q_scale
        actor_loss = torch.zeros((), device=self.device)
        bc_loss = torch.zeros((), device=self.device)
        anchor_loss = torch.zeros((), device=self.device)
        if not freeze_actor:
            for p in critic_params:
                p.requires_grad_(False)
            try:
                sampled_actions, log_prob = self.actor.sample(obs)
                min_q = torch.minimum(self.q1(obs, sampled_actions),
                                      self.q2(obs, sampled_actions))
                policy_loss = (self.alpha.detach() * log_prob -
                               effective_q_weight * min_q).mean()
                pred, _ = self.actor.sample(obs, deterministic=True, with_logprob=False)
                scale = self.actor.action_scale.clamp_min(1e-6)
                bc_loss = F.mse_loss((pred - self.actor.action_bias) / scale,
                                     (actions - self.actor.action_bias) / scale)
                if reference_weight > 0:
                    if reference_actor is None:
                        raise ValueError('reference_actor required for positive reference_weight')
                    with torch.no_grad():
                        target_action, _ = reference_actor.sample(
                            obs, deterministic=True, with_logprob=False)
                    anchor_loss = F.mse_loss(
                        (pred - target_action) / scale, torch.zeros_like(pred))
                actor_loss = policy_loss + bc_weight * bc_loss + reference_weight * anchor_loss
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_optimizer.step()
            finally:
                for p in critic_params:
                    p.requires_grad_(True)

            if self.autotune_alpha:
                alpha_loss = -(self.log_alpha * (
                    log_prob.detach() + self.target_entropy
                )).mean()
                self.alpha_optimizer.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self.alpha_optimizer.step()
        self.soft_update_targets()
        return {
            "critic_loss": float(critic_loss.detach().item()),
            "q1_loss": float(q1_loss.detach().item()),
            "q2_loss": float(q2_loss.detach().item()),
            "cql_penalty": float((cql1 + cql2).detach().item()),
            "actor_loss": float(actor_loss.detach().item()),
            "bc_loss": float(bc_loss.detach().item()),
            "anchor_loss": float(anchor_loss.detach().item()),
            "actor_frozen": int(freeze_actor),
            "alpha": float(self.alpha.detach().item()),
            "q_data_mean": float(dataset_q.detach().mean().item()),
            "q_policy_mean": float(current_q.detach().mean().item()),
            "actor_q_weight_effective": float(effective_q_weight.detach().item()),
        }

    def full_checkpoint(self) -> dict:
        return {
            **self.checkpoint_state(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "q_optimizer_state_dict": self.q_optimizer.state_dict(),
            "alpha_optimizer_state_dict": (
                self.alpha_optimizer.state_dict() if self.alpha_optimizer else None
            ),
        }
