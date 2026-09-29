from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import (
    heuristic_policy,
    infer_action_bounds,
    make_env,
    random_policy,
    reset_env,
    step_env,
)
from models.behavior_cloning import MLPBehaviorCloningPolicy
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.world_model import WorldModel
from utils import load_config


def load_mlp_policy(path: Path, device: torch.device) -> MLPBehaviorCloningPolicy:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device)
    policy = MLPBehaviorCloningPolicy(
        obs_dim=int(payload["obs_dim"]),
        action_dim=int(payload["action_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        action_limit=float(payload["action_limit"]),
    ).to(device)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()
    return policy


def load_world_model_for_diffusion(payload: dict, device: torch.device) -> WorldModel | None:
    if payload.get("condition_type") != "latent":
        return None
    path = ROOT / str(payload.get("world_model_checkpoint", ""))
    if not path.exists():
        raise FileNotFoundError(f"Missing world-model checkpoint required by diffusion: {path}")
    wm_payload = torch.load(path, map_location=device)
    model = WorldModel(
        obs_dim=int(wm_payload["obs_dim"]),
        action_dim=int(wm_payload["action_dim"]),
        latent_dim=int(wm_payload["latent_dim"]),
        hidden_dim=int(wm_payload["hidden_dim"]),
    ).to(device)
    model.load_state_dict(wm_payload["model_state_dict"])
    model.eval()
    return model


def load_diffusion_policy(
    path: Path, device: torch.device
) -> tuple[GaussianDiffusionPolicy, WorldModel | None]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device)
    config = payload["config"]
    denoiser_cfg = config["denoiser"]
    denoiser = ConditionalMLPDenoiser(
        action_dim=int(payload["action_dim"]),
        condition_dim=int(payload["condition_dim"]),
        time_dim=int(denoiser_cfg.get("time_dim", 64)),
        hidden_dim=int(denoiser_cfg.get("hidden_dim", 128)),
    )
    policy = GaussianDiffusionPolicy(
        denoiser=denoiser,
        action_dim=int(payload["action_dim"]),
        num_steps=int(config["policy"].get("num_diffusion_steps", 16)),
        action_limit=float(config["policy"].get("action_limit", 1.0)),
    ).to(device)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()
    return policy, load_world_model_for_diffusion(payload, device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "diffusion_config.yaml"))
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--mlp-checkpoint", default=str(ROOT / "checkpoints" / "mlp_bc.pt"))
    parser.add_argument(
        "--diffusion-checkpoint", default=str(ROOT / "checkpoints" / "diffusion_policy.pt")
    )
    parser.add_argument(
        "--policies",
        default="random,heuristic,mlp,diffusion",
        help="Comma-separated subset of: random,heuristic,mlp,diffusion",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device)
    env_cfg = config["env"]
    env = make_env(
        env_cfg.get("id", "toy"),
        horizon=int(env_cfg.get("horizon", 80)),
        target=float(env_cfg.get("target", 1.0)),
        action_limit=float(env_cfg.get("action_limit", 1.0)),
        seed=args.seed,
    )
    action_low, action_high = infer_action_bounds(env)

    requested = [x.strip() for x in args.policies.split(",") if x.strip()]
    valid = {"random", "heuristic", "mlp", "diffusion"}
    unknown = set(requested) - valid
    if unknown:
        raise ValueError(f"Unknown policies: {sorted(unknown)}")

    mlp_policy = None
    if "mlp" in requested:
        mlp_path = Path(args.mlp_checkpoint)
        if mlp_path.exists():
            mlp_policy = load_mlp_policy(mlp_path, device)
        else:
            print(f"Skipping mlp: checkpoint not found: {mlp_path}")
            requested.remove("mlp")

    diffusion_policy = None
    diffusion_world_model = None
    if "diffusion" in requested:
        diffusion_path = Path(args.diffusion_checkpoint)
        if diffusion_path.exists():
            diffusion_policy, diffusion_world_model = load_diffusion_policy(diffusion_path, device)
        else:
            print(f"Skipping diffusion: checkpoint not found: {diffusion_path}")
            requested.remove("diffusion")

    results: dict[str, list[float]] = {name: [] for name in requested}

    for policy_name in requested:
        for episode in range(args.episodes):
            episode_seed = args.seed + episode
            obs = reset_env(env, seed=episode_seed)
            done = False
            episode_return = 0.0
            rng = np.random.default_rng(episode_seed)
            torch.manual_seed(episode_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(episode_seed)

            while not done:
                if policy_name == "random":
                    action = random_policy(action_low, action_high, rng)
                elif policy_name == "heuristic":
                    if not hasattr(env, "action_limit"):
                        raise ValueError("Built-in heuristic is only valid for the toy environment.")
                    action = heuristic_policy(obs, action_limit=float(env.action_limit))
                elif policy_name == "mlp":
                    obs_tensor = torch.as_tensor(obs[None], dtype=torch.float32, device=device)
                    with torch.no_grad():
                        action = mlp_policy(obs_tensor)[0].cpu().numpy()
                elif policy_name == "diffusion":
                    obs_tensor = torch.as_tensor(obs[None], dtype=torch.float32, device=device)
                    with torch.no_grad():
                        condition = (
                            diffusion_world_model.encode(obs_tensor)
                            if diffusion_world_model is not None
                            else obs_tensor
                        )
                        action = diffusion_policy.sample(condition)[0].cpu().numpy()
                else:  # pragma: no cover
                    raise RuntimeError(policy_name)

                obs, reward, done, _ = step_env(env, np.asarray(action, dtype=np.float32))
                episode_return += reward

            results[policy_name].append(episode_return)

    print("\nPolicy comparison (same environment reset seeds):")
    print(f"{'policy':<12} {'mean return':>14} {'std':>12} {'episodes':>10}")
    print("-" * 52)
    for name in requested:
        values = np.asarray(results[name], dtype=np.float64)
        print(f"{name:<12} {values.mean():>14.3f} {values.std():>12.3f} {len(values):>10d}")


if __name__ == "__main__":
    main()
