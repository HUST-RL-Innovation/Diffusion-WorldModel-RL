from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import infer_env_spec, make_env_from_config
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.world_model import WorldModel
from utils import ExperimentLogger, load_config, load_torch_checkpoint, load_transition_batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_world_model(path: Path, device: torch.device) -> WorldModel:
    if not path.exists():
        raise FileNotFoundError(
            f"World model checkpoint not found: {path}. "
            "Train it first or set policy.condition_type: obs."
        )
    payload = load_torch_checkpoint(path, map_location=device)
    model = WorldModel(
        obs_dim=int(payload["obs_dim"]),
        action_dim=int(payload["action_dim"]),
        latent_dim=int(payload["latent_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def build_condition(obs: torch.Tensor, world_model: WorldModel | None) -> torch.Tensor:
    if world_model is None:
        return obs
    with torch.no_grad():
        return world_model.encode(obs)


@torch.no_grad()
def evaluate_diffusion_loss(
    policy: GaussianDiffusionPolicy,
    world_model: WorldModel | None,
    data,
    batch_size: int,
    device: torch.device,
) -> float:
    policy.eval()
    total = 0.0
    count = 0
    for start in range(0, len(data), batch_size):
        end = min(start + batch_size, len(data))
        obs = torch.as_tensor(data.obs[start:end], dtype=torch.float32, device=device)
        actions = torch.as_tensor(data.actions[start:end], dtype=torch.float32, device=device)
        condition = build_condition(obs, world_model)
        loss = policy.training_loss(condition, actions)
        n = end - start
        total += float(loss.item()) * n
        count += n
    policy.train()
    return total / count


def save_checkpoint(
    policy: GaussianDiffusionPolicy,
    config: dict,
    path: Path,
    condition_type: str,
    obs_dim: int,
    condition_dim: int,
    action_dim: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    step: int,
    val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "config": config,
            "condition_type": condition_type,
            "obs_dim": obs_dim,
            "condition_dim": condition_dim,
            "action_dim": action_dim,
            "action_low": action_low,
            "action_high": action_high,
            "world_model_checkpoint": str(config["world_model"].get("checkpoint", "")),
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "diffusion_config.yaml"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument(
        "--num-diffusion-steps",
        type=int,
        default=None,
        help="Override the training/sampling diffusion steps for ablations.",
    )
    parser.add_argument(
        "--checkpoint-name",
        default=None,
        help="Override checkpoint filename so ablation runs do not overwrite each other.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Override JSONL log name under runs/.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.num_diffusion_steps is not None:
        if args.num_diffusion_steps < 1:
            raise ValueError("--num-diffusion-steps must be >= 1")
        config["policy"]["num_diffusion_steps"] = int(args.num_diffusion_steps)
    if args.checkpoint_name is not None:
        config["training"]["checkpoint_name"] = str(args.checkpoint_name)

    seed = int(config.get("seed", 1))
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device)

    dataset_dir = ROOT / str(config["data"].get("dataset_dir", "data/toy"))
    train_data = load_transition_batch(dataset_dir / "train.npz")
    val_data = load_transition_batch(dataset_dir / "val.npz")

    env = make_env_from_config(config["env"], seed=seed)
    try:
        spec = infer_env_spec(env)
    finally:
        if hasattr(env, "close"):
            env.close()

    obs_dim = int(train_data.obs.shape[-1])
    action_dim = int(train_data.actions.shape[-1])
    if obs_dim != spec.obs_dim or action_dim != spec.action_dim:
        raise ValueError("Dataset dimensions do not match configured environment.")

    condition_type = str(config["policy"].get("condition_type", "obs"))
    world_model: WorldModel | None = None
    if condition_type == "latent":
        world_model_path = ROOT / str(
            config["world_model"].get("checkpoint", "checkpoints/world_model.pt")
        )
        world_model = load_world_model(world_model_path, device)
        if world_model.obs_dim != obs_dim or world_model.action_dim != action_dim:
            raise ValueError("World-model dimensions do not match the fixed offline dataset.")

    condition_dim = world_model.latent_dim if world_model is not None else obs_dim
    denoiser_cfg = config["denoiser"]
    denoiser = ConditionalMLPDenoiser(
        action_dim=action_dim,
        condition_dim=condition_dim,
        time_dim=int(denoiser_cfg.get("time_dim", 64)),
        hidden_dim=int(denoiser_cfg.get("hidden_dim", 128)),
    )
    policy = GaussianDiffusionPolicy(
        denoiser=denoiser,
        action_dim=action_dim,
        num_steps=int(config["policy"].get("num_diffusion_steps", 16)),
        action_low=spec.action_low,
        action_high=spec.action_high,
    ).to(device)

    train_cfg = config["training"]
    steps = int(args.steps or train_cfg.get("steps", 5000))
    batch_size = int(train_cfg.get("batch_size", 128))
    eval_every = int(train_cfg.get("eval_every", 100))
    eval_batch_size = int(train_cfg.get("eval_batch_size", 512))
    optimizer = optim.Adam(policy.parameters(), lr=float(train_cfg.get("learning_rate", 1e-3)))
    run_name = args.run_name or "diffusion_policy"
    logger = ExperimentLogger(ROOT / "runs", run_name)

    checkpoint_dir = ROOT / str(train_cfg.get("checkpoint_dir", "checkpoints"))
    checkpoint_path = checkpoint_dir / str(train_cfg.get("checkpoint_name", "diffusion_policy.pt"))
    best_val_loss = float("inf")
    best_step = -1

    print(
        f"Loaded fixed dataset: train={len(train_data)}, val={len(val_data)}, "
        f"condition={condition_type}, condition_dim={condition_dim}, action_dim={action_dim}, "
        f"action_low={spec.action_low.tolist()}, action_high={spec.action_high.tolist()}, "
        f"device={device}"
    )

    policy.train()
    for step in range(1, steps + 1):
        indices = rng.integers(0, len(train_data), size=batch_size)
        obs = torch.as_tensor(train_data.obs[indices], dtype=torch.float32, device=device)
        actions = torch.as_tensor(train_data.actions[indices], dtype=torch.float32, device=device)
        condition = build_condition(obs, world_model)

        loss = policy.training_loss(condition, actions)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        should_log = step == 1 or step % int(train_cfg.get("log_every", 50)) == 0
        should_eval = step == 1 or step % eval_every == 0 or step == steps
        metrics = {"train_diffusion_loss": float(loss.item())}

        if should_eval:
            val_loss = evaluate_diffusion_loss(
                policy, world_model, val_data, eval_batch_size, device
            )
            metrics["val_diffusion_loss"] = val_loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
                save_checkpoint(
                    policy,
                    config,
                    checkpoint_path,
                    condition_type,
                    obs_dim,
                    condition_dim,
                    action_dim,
                    spec.action_low,
                    spec.action_high,
                    step,
                    val_loss,
                )
                print(f"Saved new best checkpoint: {checkpoint_path} (val_loss={val_loss:.6f})")

        if should_log or should_eval:
            logger.log(step, metrics)

    print(
        f"Training finished. Best validation diffusion loss: {best_val_loss:.6f} "
        f"at step {best_step}; checkpoint={checkpoint_path}"
    )


if __name__ == "__main__":
    main()
