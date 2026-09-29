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
from models.behavior_cloning import MLPBehaviorCloningPolicy
from utils import ExperimentLogger, load_config, load_transition_batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_loss(policy, data, batch_size: int, device: torch.device) -> float:
    policy.eval()
    total = 0.0
    count = 0
    for start in range(0, len(data), batch_size):
        end = min(start + batch_size, len(data))
        obs = torch.as_tensor(data.obs[start:end], dtype=torch.float32, device=device)
        actions = torch.as_tensor(data.actions[start:end], dtype=torch.float32, device=device)
        loss = policy.training_loss(obs, actions)
        n = end - start
        total += float(loss.item()) * n
        count += n
    policy.train()
    return total / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "mlp_bc_config.yaml"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 2))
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

    model_cfg = config["model"]
    policy = MLPBehaviorCloningPolicy(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        action_low=spec.action_low,
        action_high=spec.action_high,
    ).to(device)

    train_cfg = config["training"]
    steps = int(args.steps or train_cfg.get("steps", 3000))
    batch_size = int(train_cfg.get("batch_size", 128))
    eval_every = int(train_cfg.get("eval_every", 100))
    eval_batch_size = int(train_cfg.get("eval_batch_size", 512))
    optimizer = optim.Adam(policy.parameters(), lr=float(train_cfg.get("learning_rate", 1e-3)))
    logger = ExperimentLogger(ROOT / "runs", "mlp_bc")

    checkpoint_dir = ROOT / str(train_cfg.get("checkpoint_dir", "checkpoints"))
    checkpoint_path = checkpoint_dir / str(train_cfg.get("checkpoint_name", "mlp_bc.pt"))
    best_val_loss = float("inf")

    print(
        f"Loaded fixed dataset: train={len(train_data)}, val={len(val_data)}, "
        f"obs_dim={obs_dim}, action_dim={action_dim}, "
        f"action_low={spec.action_low.tolist()}, action_high={spec.action_high.tolist()}, "
        f"device={device}"
    )

    for step in range(1, steps + 1):
        indices = rng.integers(0, len(train_data), size=batch_size)
        obs = torch.as_tensor(train_data.obs[indices], dtype=torch.float32, device=device)
        actions = torch.as_tensor(train_data.actions[indices], dtype=torch.float32, device=device)

        loss = policy.training_loss(obs, actions)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        should_log = step == 1 or step % int(train_cfg.get("log_every", 50)) == 0
        should_eval = step == 1 or step % eval_every == 0 or step == steps
        metrics = {"train_bc_loss": float(loss.item())}

        if should_eval:
            val_loss = evaluate_loss(policy, val_data, eval_batch_size, device)
            metrics["val_bc_loss"] = val_loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "policy_state_dict": policy.state_dict(),
                        "config": config,
                        "obs_dim": obs_dim,
                        "action_dim": action_dim,
                        "hidden_dim": policy.hidden_dim,
                        "action_low": spec.action_low,
                        "action_high": spec.action_high,
                        "step": step,
                        "val_loss": val_loss,
                    },
                    checkpoint_path,
                )
                print(f"Saved new best checkpoint: {checkpoint_path} (val_loss={val_loss:.6f})")

        if should_log or should_eval:
            logger.log(step, metrics)

    print(f"Training finished. Best validation BC loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()
