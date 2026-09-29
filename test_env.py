from __future__ import annotations

import numpy as np
import torch

from envs import collect_transitions, infer_env_spec, make_env
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac import SACAgent
from models.world_model import WorldModel, world_model_loss
from utils import ReplayBuffer


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    env = make_env("toy", seed=0)
    spec = infer_env_spec(env)
    data = collect_transitions(env, num_episodes=2, seed=0, env_id="toy")
    print(
        f"dataset: obs={data.obs.shape}, actions={data.actions.shape}, "
        f"rewards={data.rewards.shape}, terminals={data.terminals.shape}, "
        f"timeouts={data.timeouts.shape}"
    )

    obs = torch.as_tensor(data.obs[:8], device=device)
    actions = torch.as_tensor(data.actions[:8], device=device)
    rewards = torch.as_tensor(data.rewards[:8], device=device)
    next_obs = torch.as_tensor(data.next_obs[:8], device=device)

    world_model = WorldModel(obs_dim=spec.obs_dim, action_dim=spec.action_dim).to(device)
    loss, metrics = world_model_loss(
        world_model,
        {"obs": obs, "actions": actions, "rewards": rewards, "next_obs": next_obs},
    )
    print("world model loss:", float(loss.item()))
    print("world model metrics:", {k: float(v.item()) for k, v in metrics.items()})

    denoiser = ConditionalMLPDenoiser(
        action_dim=spec.action_dim, condition_dim=spec.obs_dim
    ).to(device)
    policy = GaussianDiffusionPolicy(
        denoiser,
        action_dim=spec.action_dim,
        action_low=spec.action_low,
        action_high=spec.action_high,
    ).to(device)
    diffusion_loss = policy.training_loss(obs, actions)
    sampled_action = policy.sample(obs[:2])
    print("diffusion loss:", float(diffusion_loss.item()))
    print("sampled action shape:", tuple(sampled_action.shape))

    # SAC one-update smoke test on the same tiny continuous-control interface.
    sac = SACAgent(
        obs_dim=spec.obs_dim,
        action_dim=spec.action_dim,
        action_low=spec.action_low,
        action_high=spec.action_high,
        hidden_dim=64,
        device=device,
    )
    replay = ReplayBuffer(spec.obs_dim, spec.action_dim, capacity=256, seed=0)
    terminals = data.terminals if data.terminals is not None else data.dones
    for i in range(min(len(data), 128)):
        replay.add(
            data.obs[i],
            data.actions[i],
            float(data.rewards[i]),
            data.next_obs[i],
            bool(terminals[i]),
        )
    sac_metrics = sac.update(replay.sample(32, device))
    sac_action = sac.act(np.asarray(data.obs[0]), deterministic=False)
    print("sac metrics:", sac_metrics)
    print("sac action:", sac_action)
    print("smoke test passed")

    if hasattr(env, "close"):
        env.close()


if __name__ == "__main__":
    main()
