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

from models.world_model import WorldModel, world_model_loss
from utils import ExperimentLogger, load_config, load_transition_batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_batch(data, indices: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "obs": torch.as_tensor(data.obs[indices], dtype=torch.float32, device=device),
        "actions": torch.as_tensor(data.actions[indices], dtype=torch.float32, device=device),
        "rewards": torch.as_tensor(data.rewards[indices], dtype=torch.float32, device=device),
        "next_obs": torch.as_tensor(data.next_obs[indices], dtype=torch.float32, device=device),
        "dones": torch.as_tensor(data.dones[indices], dtype=torch.float32, device=device),
    }


@torch.no_grad()
def evaluate_model(model: WorldModel, data, batch_size: int, device: torch.device) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0

    for start in range(0, len(data), batch_size):
        indices = np.arange(start, min(start + batch_size, len(data)))
        batch = make_batch(data, indices, device)
        _, metrics = world_model_loss(model, batch)
        n = len(indices)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value.item()) * n
        count += n

    model.train()
    return {f"val_{key}": value / count for key, value in totals.items()}


def save_checkpoint(model: WorldModel, config: dict, path: Path, step: int, val_loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "obs_dim": model.obs_dim,
            "action_dim": model.action_dim,
            "latent_dim": model.latent_dim,
            "hidden_dim": model.hidden_dim,
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "world_model_config.yaml"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 0))
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device)

    dataset_dir = ROOT / str(config["data"].get("dataset_dir", "data/toy"))
    train_data = load_transition_batch(dataset_dir / "train.npz")
    val_data = load_transition_batch(dataset_dir / "val.npz")

    obs_dim = int(train_data.obs.shape[-1])
    action_dim = int(train_data.actions.shape[-1])
    model_cfg = config["model"]
    model = WorldModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
        latent_dim=int(model_cfg.get("latent_dim", 32)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
    ).to(device)

    train_cfg = config["training"]
    steps = int(args.steps or train_cfg.get("steps", 3000))
    batch_size = int(train_cfg.get("batch_size", 128))
    eval_every = int(train_cfg.get("eval_every", 100))
    eval_batch_size = int(train_cfg.get("eval_batch_size", 512))
    optimizer = optim.Adam(model.parameters(), lr=float(train_cfg.get("learning_rate", 1e-3)))
    logger = ExperimentLogger(ROOT / "runs", "world_model")

    checkpoint_dir = ROOT / str(train_cfg.get("checkpoint_dir", "checkpoints"))
    checkpoint_path = checkpoint_dir / str(train_cfg.get("checkpoint_name", "world_model.pt"))
    best_val_loss = float("inf")

    print(
        f"Loaded fixed dataset: train={len(train_data)}, val={len(val_data)}, "
        f"obs_dim={obs_dim}, action_dim={action_dim}, device={device}"
    )

    for step in range(1, steps + 1):
        indices = rng.integers(0, len(train_data), size=batch_size)
        batch = make_batch(train_data, indices, device)
        loss, metrics = world_model_loss(model, batch)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        should_log = step == 1 or step % int(train_cfg.get("log_every", 50)) == 0
        should_eval = step == 1 or step % eval_every == 0 or step == steps

        log_metrics = {f"train_{k}": float(v.item()) for k, v in metrics.items()}
        if should_eval:
            val_metrics = evaluate_model(model, val_data, eval_batch_size, device)
            log_metrics.update(val_metrics)
            val_loss = val_metrics["val_loss"]
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, config, checkpoint_path, step, val_loss)
                print(f"Saved new best checkpoint: {checkpoint_path} (val_loss={val_loss:.6f})")

        if should_log or should_eval:
            logger.log(step, log_metrics)

    print(f"Training finished. Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()
