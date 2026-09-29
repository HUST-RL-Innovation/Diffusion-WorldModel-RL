from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.world_model import WorldModel
from utils import load_torch_checkpoint, load_transition_batch


def load_model(path: Path, device: torch.device) -> WorldModel:
    if not path.exists():
        raise FileNotFoundError(f"Missing world-model checkpoint: {path}")
    payload = load_torch_checkpoint(path, map_location=device)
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
def one_step_metrics(
    model: WorldModel, data, device: torch.device
) -> tuple[float, float, np.ndarray]:
    obs = torch.as_tensor(data.obs, dtype=torch.float32, device=device)
    actions = torch.as_tensor(data.actions, dtype=torch.float32, device=device)
    rewards = torch.as_tensor(data.rewards, dtype=torch.float32, device=device)
    next_obs = torch.as_tensor(data.next_obs, dtype=torch.float32, device=device)

    output = model(obs, actions)
    squared_error = (output.next_obs - next_obs) ** 2
    obs_mse = torch.mean(squared_error).item()
    per_dim_mse = torch.mean(squared_error, dim=0).cpu().numpy()
    reward_mse = torch.mean((output.reward - rewards) ** 2).item()
    return float(obs_mse), float(reward_mse), per_dim_mse.astype(np.float64)


def _wrapped_angle_error(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    delta = pred - target
    return np.abs((delta + np.pi) % (2.0 * np.pi) - np.pi)


@torch.no_grad()
def rollout_diagnostics(
    model: WorldModel,
    data,
    horizons: list[int],
    device: torch.device,
    pendulum: bool,
) -> dict[int, dict[str, object]]:
    if data.episode_ids is None:
        raise ValueError("Test dataset must contain episode_ids for rollout evaluation.")

    requested = sorted(set(horizons))
    obs_dim = int(data.obs.shape[-1])
    accum = {
        h: {
            "sum_sq": 0.0,
            "sum_sq_dim": np.zeros(obs_dim, dtype=np.float64),
            "count": 0,
            "circle_abs_sum": 0.0,
            "angle_abs_sum": 0.0,
        }
        for h in requested
    }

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

                if step not in accum:
                    continue

                pred = predicted_obs[0].detach().cpu().numpy().astype(np.float64)
                target = episode_next_obs[start + step - 1].astype(np.float64)
                sq = (pred - target) ** 2
                bucket = accum[step]
                bucket["sum_sq"] += float(sq.sum())
                bucket["sum_sq_dim"] += sq
                bucket["count"] += 1

                if pendulum and obs_dim >= 2:
                    # Pendulum observation is [cos(theta), sin(theta), theta_dot].
                    circle_norm_sq = float(pred[0] ** 2 + pred[1] ** 2)
                    bucket["circle_abs_sum"] += abs(circle_norm_sq - 1.0)
                    pred_angle = np.arctan2(pred[1], pred[0])
                    target_angle = np.arctan2(target[1], target[0])
                    bucket["angle_abs_sum"] += float(
                        _wrapped_angle_error(
                            np.asarray([pred_angle]), np.asarray([target_angle])
                        )[0]
                    )

    result: dict[int, dict[str, object]] = {}
    for horizon in requested:
        bucket = accum[horizon]
        count = int(bucket["count"])
        if count == 0:
            result[horizon] = {
                "obs_mse": float("nan"),
                "per_dim_mse": np.full(obs_dim, np.nan),
                "circle_constraint_mae": float("nan"),
                "angle_mae_rad": float("nan"),
                "count": 0,
            }
            continue
        result[horizon] = {
            "obs_mse": float(bucket["sum_sq"] / (count * obs_dim)),
            "per_dim_mse": np.asarray(bucket["sum_sq_dim"], dtype=np.float64) / count,
            "circle_constraint_mae": (
                float(bucket["circle_abs_sum"] / count) if pendulum else float("nan")
            ),
            "angle_mae_rad": (
                float(bucket["angle_abs_sum"] / count) if pendulum else float("nan")
            ),
            "count": count,
        }
    return result


@torch.no_grad()
def trajectory_diagnostic(
    model: WorldModel,
    data,
    device: torch.device,
    max_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    if data.episode_ids is None:
        raise ValueError("Test dataset must contain episode_ids for trajectory diagnostics.")
    episode_id = np.unique(data.episode_ids)[0]
    indices = np.flatnonzero(data.episode_ids == episode_id)
    steps = min(max_steps, len(indices))
    if steps < 1:
        raise ValueError("Selected test episode is empty.")

    true_obs = [data.obs[indices[0]].astype(np.float64)]
    predicted_obs = [data.obs[indices[0]].astype(np.float64)]
    latent = model.encode(
        torch.as_tensor(data.obs[indices[0] : indices[0] + 1], dtype=torch.float32, device=device)
    )
    for local_step in range(steps):
        action = torch.as_tensor(
            data.actions[indices[local_step] : indices[local_step] + 1],
            dtype=torch.float32,
            device=device,
        )
        latent, _, pred = model.imagine_step(latent, action)
        predicted_obs.append(pred[0].detach().cpu().numpy().astype(np.float64))
        true_obs.append(data.next_obs[indices[local_step]].astype(np.float64))

    return np.stack(true_obs), np.stack(predicted_obs)


def save_rollout_plots(
    run_dir: Path,
    prefix: str,
    horizons: list[int],
    diagnostics: dict[int, dict[str, object]],
    pendulum: bool,
) -> list[Path]:
    saved: list[Path] = []
    aggregate = [float(diagnostics[h]["obs_mse"]) for h in horizons]

    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(111)
    ax.plot(horizons, aggregate, marker="o")
    ax.set_xlabel("Rollout horizon")
    ax.set_ylabel("Observation MSE")
    ax.set_title("World-model open-loop rollout error")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = run_dir / f"{prefix}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(path)

    obs_dim = len(np.asarray(diagnostics[horizons[0]]["per_dim_mse"]))
    labels = (
        ["cos(theta)", "sin(theta)", "theta_dot"]
        if pendulum and obs_dim == 3
        else [f"obs_{i}" for i in range(obs_dim)]
    )
    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(111)
    for dim in range(obs_dim):
        ax.plot(
            horizons,
            [float(np.asarray(diagnostics[h]["per_dim_mse"])[dim]) for h in horizons],
            marker="o",
            label=labels[dim],
        )
    ax.set_xlabel("Rollout horizon")
    ax.set_ylabel("Per-dimension MSE")
    ax.set_title("World-model rollout error by observation dimension")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = run_dir / f"{prefix}_per_dim.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    saved.append(path)

    if pendulum:
        fig = plt.figure(figsize=(7, 4.5))
        ax = fig.add_subplot(111)
        ax.plot(
            horizons,
            [float(diagnostics[h]["circle_constraint_mae"]) for h in horizons],
            marker="o",
            label="|cos^2 + sin^2 - 1|",
        )
        ax.set_xlabel("Rollout horizon")
        ax.set_ylabel("Constraint MAE")
        ax.set_title("Pendulum state-manifold violation")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = run_dir / f"{prefix}_constraint.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        saved.append(path)

    return saved


def save_trajectory_plot(
    run_dir: Path,
    prefix: str,
    true_obs: np.ndarray,
    pred_obs: np.ndarray,
    pendulum: bool,
) -> tuple[Path, Path]:
    obs_dim = true_obs.shape[1]
    labels = (
        ["cos(theta)", "sin(theta)", "theta_dot"]
        if pendulum and obs_dim == 3
        else [f"obs_{i}" for i in range(obs_dim)]
    )
    steps = np.arange(true_obs.shape[0])

    fig, axes = plt.subplots(obs_dim, 1, figsize=(8, 2.7 * obs_dim), sharex=True)
    if obs_dim == 1:
        axes = [axes]
    for dim, ax in enumerate(axes):
        ax.plot(steps, true_obs[:, dim], label="true")
        ax.plot(steps, pred_obs[:, dim], label="predicted")
        ax.set_ylabel(labels[dim])
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel("Open-loop step")
    fig.suptitle("One test trajectory: true vs open-loop world-model prediction")
    fig.tight_layout()
    figure_path = run_dir / f"{prefix}_trajectory.png"
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)

    csv_path = run_dir / f"{prefix}_trajectory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["step"]
        for dim in range(obs_dim):
            header += [f"true_{labels[dim]}", f"pred_{labels[dim]}"]
        if pendulum and obs_dim >= 2:
            header += ["true_circle_norm_sq", "pred_circle_norm_sq"]
        writer.writerow(header)
        for step in range(true_obs.shape[0]):
            row: list[float | int] = [step]
            for dim in range(obs_dim):
                row += [float(true_obs[step, dim]), float(pred_obs[step, dim])]
            if pendulum and obs_dim >= 2:
                row += [
                    float(true_obs[step, 0] ** 2 + true_obs[step, 1] ** 2),
                    float(pred_obs[step, 0] ** 2 + pred_obs[step, 1] ** 2),
                ]
            writer.writerow(row)
    return figure_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "world_model.pt"))
    parser.add_argument("--dataset", default=str(ROOT / "data" / "toy" / "test.npz"))
    parser.add_argument("--horizons", default="1,5,10,20,40")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-prefix", default="world_model_rollout")
    parser.add_argument(
        "--env-id",
        default="auto",
        help="Use Pendulum-v1 to enable angle/manifold diagnostics. 'auto' infers from paths.",
    )
    parser.add_argument(
        "--trajectory-steps",
        type=int,
        default=None,
        help="Open-loop steps for the single-trajectory diagnostic; defaults to max horizon.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(Path(args.checkpoint), device)
    data = load_transition_batch(Path(args.dataset))
    horizons = sorted({int(x.strip()) for x in args.horizons.split(",") if x.strip()})
    if not horizons or min(horizons) < 1:
        raise ValueError("horizons must contain positive integers")

    auto_text = f"{args.checkpoint} {args.dataset} {args.output_prefix}".lower()
    env_id = args.env_id if args.env_id != "auto" else ("Pendulum-v1" if "pendulum" in auto_text else "unknown")
    pendulum = env_id.lower().startswith("pendulum")

    obs_mse, reward_mse, one_step_per_dim = one_step_metrics(model, data, device)
    diagnostics = rollout_diagnostics(model, data, horizons, device, pendulum=pendulum)

    print(f"test one-step next_obs MSE: {obs_mse:.8f}")
    print(f"test one-step reward MSE:   {reward_mse:.8f}")
    print("one-step next_obs MSE by dimension:")
    for dim, value in enumerate(one_step_per_dim):
        print(f"  obs_{dim}: {value:.8f}")

    print("open-loop rollout diagnostics:")
    for horizon in horizons:
        row = diagnostics[horizon]
        per_dim = ", ".join(
            f"d{i}={float(v):.6f}" for i, v in enumerate(np.asarray(row["per_dim_mse"]))
        )
        extra = ""
        if pendulum:
            extra = (
                f", circle_mae={float(row['circle_constraint_mae']):.6f}, "
                f"angle_mae_rad={float(row['angle_mae_rad']):.6f}"
            )
        print(
            f"  {horizon:>3d}-step MSE: {float(row['obs_mse']):.8f} "
            f"({per_dim}{extra}, n={int(row['count'])})"
        )

    run_dir = ROOT / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / f"{args.output_prefix}.csv"
    obs_dim = int(data.obs.shape[-1])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["horizon", "obs_mse", *[f"obs_{i}_mse" for i in range(obs_dim)]]
        if pendulum:
            header += ["circle_constraint_mae", "angle_mae_rad"]
        header += ["num_samples"]
        writer.writerow(header)
        for horizon in horizons:
            row = diagnostics[horizon]
            values: list[float | int] = [
                horizon,
                float(row["obs_mse"]),
                *[float(x) for x in np.asarray(row["per_dim_mse"])],
            ]
            if pendulum:
                values += [
                    float(row["circle_constraint_mae"]),
                    float(row["angle_mae_rad"]),
                ]
            values += [int(row["count"])]
            writer.writerow(values)

    figure_paths = save_rollout_plots(
        run_dir, args.output_prefix, horizons, diagnostics, pendulum=pendulum
    )
    trajectory_steps = args.trajectory_steps or max(horizons)
    true_obs, pred_obs = trajectory_diagnostic(
        model, data, device, max_steps=trajectory_steps
    )
    trajectory_figure, trajectory_csv = save_trajectory_plot(
        run_dir, args.output_prefix, true_obs, pred_obs, pendulum=pendulum
    )

    print(f"Saved metrics: {csv_path}")
    for path in figure_paths:
        print(f"Saved figure:  {path}")
    print(f"Saved trajectory figure: {trajectory_figure}")
    print(f"Saved trajectory data:   {trajectory_csv}")


if __name__ == "__main__":
    main()
