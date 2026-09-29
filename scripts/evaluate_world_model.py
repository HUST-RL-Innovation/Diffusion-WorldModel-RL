from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.world_model import WorldModel
from utils import load_transition_batch


def load_model(path: Path, device: torch.device) -> WorldModel:
    if not path.exists():
        raise FileNotFoundError(f"Missing world-model checkpoint: {path}")
    payload = torch.load(path, map_location=device)
    model = WorldModel(
        obs_dim=int(payload["obs_dim"]),
        action_dim=int(payload["action_dim"]),
        latent_dim=int(payload["latent_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def one_step_metrics(model: WorldModel, data, device: torch.device) -> tuple[float, float]:
    obs = torch.as_tensor(data.obs, dtype=torch.float32, device=device)
    actions = torch.as_tensor(data.actions, dtype=torch.float32, device=device)
    rewards = torch.as_tensor(data.rewards, dtype=torch.float32, device=device)
    next_obs = torch.as_tensor(data.next_obs, dtype=torch.float32, device=device)

    output = model(obs, actions)
    obs_mse = torch.mean((output.next_obs - next_obs) ** 2).item()
    reward_mse = torch.mean((output.reward - rewards) ** 2).item()
    return float(obs_mse), float(reward_mse)


@torch.no_grad()
def rollout_errors(
    model: WorldModel,
    data,
    horizons: list[int],
    device: torch.device,
) -> dict[int, float]:
    if data.episode_ids is None:
        raise ValueError("Test dataset must contain episode_ids for rollout evaluation.")

    requested = sorted(set(horizons))
    errors: dict[int, list[float]] = {h: [] for h in requested}

    for episode_id in np.unique(data.episode_ids):
        indices = np.flatnonzero(data.episode_ids == episode_id)
        if len(indices) == 0:
            continue

        episode_obs = data.obs[indices]
        episode_actions = data.actions[indices]
        episode_next_obs = data.next_obs[indices]

        max_h = max(requested)
        for start in range(len(indices)):
            available = len(indices) - start
            if available < 1:
                continue

            initial_obs = torch.as_tensor(
                episode_obs[start : start + 1], dtype=torch.float32, device=device
            )
            latent = model.encode(initial_obs)

            rollout_limit = min(max_h, available)
            for step in range(1, rollout_limit + 1):
                action = torch.as_tensor(
                    episode_actions[start + step - 1 : start + step],
                    dtype=torch.float32,
                    device=device,
                )
                latent, _, predicted_obs = model.imagine_step(latent, action)

                if step in errors:
                    target_obs = torch.as_tensor(
                        episode_next_obs[start + step - 1 : start + step],
                        dtype=torch.float32,
                        device=device,
                    )
                    mse = torch.mean((predicted_obs - target_obs) ** 2).item()
                    errors[step].append(float(mse))

    return {
        h: float(np.mean(values)) if values else float("nan")
        for h, values in errors.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "world_model.pt"))
    parser.add_argument("--dataset", default=str(ROOT / "data" / "toy" / "test.npz"))
    parser.add_argument("--horizons", default="1,5,10,20,40")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(Path(args.checkpoint), device)
    data = load_transition_batch(Path(args.dataset))
    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]

    obs_mse, reward_mse = one_step_metrics(model, data, device)
    horizon_errors = rollout_errors(model, data, horizons, device)

    print(f"test one-step next_obs MSE: {obs_mse:.8f}")
    print(f"test one-step reward MSE:   {reward_mse:.8f}")
    print("open-loop rollout error:")
    for horizon in horizons:
        print(f"  {horizon:>2d}-step MSE: {horizon_errors[horizon]:.8f}")

    run_dir = ROOT / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "world_model_rollout.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["horizon", "obs_mse"])
        for horizon in horizons:
            writer.writerow([horizon, horizon_errors[horizon]])

    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(111)
    ax.plot(horizons, [horizon_errors[h] for h in horizons], marker="o")
    ax.set_xlabel("Rollout horizon")
    ax.set_ylabel("Observation MSE")
    ax.set_title("World-model open-loop rollout error")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    figure_path = run_dir / "world_model_rollout.png"
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)

    print(f"Saved metrics: {csv_path}")
    print(f"Saved figure:  {figure_path}")


if __name__ == "__main__":
    main()
