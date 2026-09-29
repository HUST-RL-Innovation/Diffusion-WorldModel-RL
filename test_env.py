from __future__ import annotations

import torch

from envs import collect_transitions, make_env
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.world_model import WorldModel, world_model_loss


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    env = make_env("toy", seed=0)
    data = collect_transitions(env, num_episodes=2, seed=0)
    print(
        f"dataset: obs={data.obs.shape}, actions={data.actions.shape}, "
        f"rewards={data.rewards.shape}"
    )

    obs = torch.as_tensor(data.obs[:8], device=device)
    actions = torch.as_tensor(data.actions[:8], device=device)
    rewards = torch.as_tensor(data.rewards[:8], device=device)
    next_obs = torch.as_tensor(data.next_obs[:8], device=device)

    world_model = WorldModel(obs_dim=3, action_dim=1).to(device)
    loss, metrics = world_model_loss(
        world_model,
        {"obs": obs, "actions": actions, "rewards": rewards, "next_obs": next_obs},
    )
    print("world model loss:", float(loss.item()))
    print("world model metrics:", {k: float(v.item()) for k, v in metrics.items()})

    denoiser = ConditionalMLPDenoiser(action_dim=1, condition_dim=3).to(device)
    policy = GaussianDiffusionPolicy(denoiser, action_dim=1).to(device)
    diffusion_loss = policy.training_loss(obs, actions)
    sampled_action = policy.sample(obs[:2])
    print("diffusion loss:", float(diffusion_loss.item()))
    print("sampled action shape:", tuple(sampled_action.shape))
    print("smoke test passed")


if __name__ == "__main__":
    main()
