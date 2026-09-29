from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import (
    infer_env_spec,
    make_env_from_config,
    named_heuristic_policy,
    random_policy,
    reset_env,
    step_env_full,
)
from models.behavior_cloning import MLPBehaviorCloningPolicy
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac import build_sac_agent_from_checkpoint
from models.world_model import WorldModel
from utils import load_config, load_torch_checkpoint


def load_mlp_policy(path: Path, device: torch.device) -> MLPBehaviorCloningPolicy:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = load_torch_checkpoint(path, map_location=device)
    action_low = payload.get("action_low")
    action_high = payload.get("action_high")
    policy = MLPBehaviorCloningPolicy(
        obs_dim=int(payload["obs_dim"]),
        action_dim=int(payload["action_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        action_limit=float(payload.get("action_limit", 1.0)),
        action_low=action_low,
        action_high=action_high,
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
    wm_payload = load_torch_checkpoint(path, map_location=device)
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
    payload = load_torch_checkpoint(path, map_location=device)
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
        action_low=payload.get("action_low"),
        action_high=payload.get("action_high"),
    ).to(device)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()
    return policy, load_world_model_for_diffusion(payload, device)


def default_checkpoint(env_id: str, kind: str, config: dict) -> Path:
    is_pendulum = env_id.lower().startswith("pendulum")
    if kind == "mlp":
        name = "mlp_bc_pendulum.pt" if is_pendulum else "mlp_bc.pt"
    elif kind == "diffusion":
        name = str(
            config.get("training", {}).get(
                "checkpoint_name",
                "diffusion_pendulum.pt" if is_pendulum else "diffusion_policy.pt",
            )
        )
    elif kind == "sac":
        name = "sac_pendulum.pt" if is_pendulum else "sac_toy_smoke.pt"
    else:
        raise ValueError(kind)
    return ROOT / "checkpoints" / name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "diffusion_config.yaml"))
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--mlp-checkpoint", default=None)
    parser.add_argument("--diffusion-checkpoint", default=None)
    parser.add_argument("--sac-checkpoint", default=None)
    parser.add_argument(
        "--policies",
        default="random,heuristic,mlp,diffusion,sac",
        help=(
            "Comma-separated subset of: random,heuristic,mlp,diffusion,"
            "diffusion_mean,sac"
        ),
    )
    parser.add_argument(
        "--diffusion-samples",
        type=int,
        default=8,
        help="Number of stochastic diffusion samples averaged by diffusion_mean.",
    )
    parser.add_argument(
        "--reference",
        default="auto",
        help="Paired-comparison reference policy. auto prefers sac, then heuristic.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device)
    env_cfg = config["env"]
    env_id = str(env_cfg.get("id", "toy"))
    env = make_env_from_config(env_cfg, seed=args.seed)
    spec = infer_env_spec(env)

    requested = [x.strip() for x in args.policies.split(",") if x.strip()]
    valid = {"random", "heuristic", "mlp", "diffusion", "diffusion_mean", "sac"}
    unknown = set(requested) - valid
    if unknown:
        raise ValueError(f"Unknown policies: {sorted(unknown)}")

    mlp_policy = None
    if "mlp" in requested:
        mlp_path = Path(args.mlp_checkpoint) if args.mlp_checkpoint else default_checkpoint(env_id, "mlp", config)
        if mlp_path.exists():
            mlp_policy = load_mlp_policy(mlp_path, device)
        else:
            print(f"Skipping mlp: checkpoint not found: {mlp_path}")
            requested.remove("mlp")

    diffusion_policy = None
    diffusion_world_model = None
    if "diffusion" in requested or "diffusion_mean" in requested:
        diffusion_path = (
            Path(args.diffusion_checkpoint)
            if args.diffusion_checkpoint
            else default_checkpoint(env_id, "diffusion", config)
        )
        if diffusion_path.exists():
            diffusion_policy, diffusion_world_model = load_diffusion_policy(diffusion_path, device)
        else:
            print(f"Skipping diffusion: checkpoint not found: {diffusion_path}")
            if "diffusion" in requested:
                requested.remove("diffusion")
            if "diffusion_mean" in requested:
                requested.remove("diffusion_mean")

    sac_agent = None
    if "sac" in requested:
        sac_path = Path(args.sac_checkpoint) if args.sac_checkpoint else default_checkpoint(env_id, "sac", config)
        if sac_path.exists():
            sac_agent, _ = build_sac_agent_from_checkpoint(
                sac_path, device=device, load_critics=False
            )
        else:
            print(f"Skipping sac: checkpoint not found: {sac_path}")
            requested.remove("sac")

    results: dict[str, list[float]] = {name: [] for name in requested}
    try:
        for policy_name in requested:
            for episode in range(args.episodes):
                episode_seed = args.seed + episode
                obs = reset_env(env, seed=episode_seed)
                episode_done = False
                episode_return = 0.0
                rng = np.random.default_rng(episode_seed)
                torch.manual_seed(episode_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(episode_seed)

                while not episode_done:
                    if policy_name == "random":
                        action = random_policy(spec.action_low, spec.action_high, rng)
                    elif policy_name == "heuristic":
                        action = named_heuristic_policy(
                            env_id,
                            obs,
                            spec.action_low,
                            spec.action_high,
                            noise_scale=0.0,
                            rng=rng,
                        )
                    elif policy_name == "mlp":
                        obs_tensor = torch.as_tensor(obs[None], dtype=torch.float32, device=device)
                        with torch.no_grad():
                            action = mlp_policy(obs_tensor)[0].cpu().numpy()
                    elif policy_name in {"diffusion", "diffusion_mean"}:
                        obs_tensor = torch.as_tensor(obs[None], dtype=torch.float32, device=device)
                        with torch.no_grad():
                            condition = (
                                diffusion_world_model.encode(obs_tensor)
                                if diffusion_world_model is not None
                                else obs_tensor
                            )
                            if policy_name == "diffusion_mean":
                                action_tensor = diffusion_policy.sample_mean(
                                    condition, num_samples=args.diffusion_samples
                                )
                            else:
                                action_tensor = diffusion_policy.sample(condition)
                            action = action_tensor[0].cpu().numpy()
                    elif policy_name == "sac":
                        action = sac_agent.act(obs, deterministic=True)
                    else:  # pragma: no cover
                        raise RuntimeError(policy_name)

                    obs, reward, terminated, truncated, _ = step_env_full(
                        env, np.asarray(action, dtype=np.float32)
                    )
                    episode_done = bool(terminated or truncated)
                    episode_return += reward

                results[policy_name].append(episode_return)
    finally:
        if hasattr(env, "close"):
            env.close()

    print(f"\nPolicy comparison on {env_id} (same environment reset seeds):")
    print(f"{'policy':<12} {'mean return':>14} {'std':>12} {'episodes':>10}")
    print("-" * 52)
    for name in requested:
        values = np.asarray(results[name], dtype=np.float64)
        print(f"{name:<12} {values.mean():>14.3f} {values.std():>12.3f} {len(values):>10d}")

    if args.reference == "auto":
        reference = "sac" if "sac" in results else ("heuristic" if "heuristic" in results else None)
    else:
        reference = args.reference
        if reference not in results:
            raise ValueError(
                f"Requested reference policy {reference!r} is not among evaluated policies: {requested}"
            )
    if reference is not None and len(results) > 1:
        reference_values = np.asarray(results[reference], dtype=np.float64)
        print(f"\nPaired return delta relative to {reference} (same seeds):")
        for name in requested:
            if name == reference:
                continue
            delta = np.asarray(results[name], dtype=np.float64) - reference_values
            sem = delta.std(ddof=1) / np.sqrt(len(delta)) if len(delta) > 1 else 0.0
            ci95 = 1.96 * sem
            print(f"  {name:<10}: mean_delta={delta.mean():>8.3f}, approx_95%_CI=+/-{ci95:.3f}")

    run_dir = ROOT / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", env_id.lower()).strip("_")
    csv_path = run_dir / f"policy_returns_{slug}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "seed", *requested])
        for episode in range(args.episodes):
            writer.writerow(
                [episode, args.seed + episode, *[results[name][episode] for name in requested]]
            )
    print(f"Saved paired episode returns: {csv_path}")


if __name__ == "__main__":
    main()
