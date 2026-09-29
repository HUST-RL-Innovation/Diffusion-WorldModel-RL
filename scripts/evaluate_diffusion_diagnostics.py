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

from models.sac import build_sac_agent_from_checkpoint
from scripts.evaluate_policy import load_diffusion_policy, load_mlp_policy
from utils import load_config, load_transition_batch


def _mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2))


def _mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def _saturation_rate(
    actions: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    fraction: float = 0.01,
) -> float:
    width = np.maximum(high - low, 1e-8)
    near_low = actions <= (low + fraction * width)
    near_high = actions >= (high - fraction * width)
    return float(np.mean(np.logical_or(near_low, near_high)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "diffusion_pendulum.yaml"))
    parser.add_argument("--dataset", default=str(ROOT / "data" / "pendulum" / "test.npz"))
    parser.add_argument("--mlp-checkpoint", default=str(ROOT / "checkpoints" / "mlp_bc_pendulum.pt"))
    parser.add_argument("--diffusion-checkpoint", default=str(ROOT / "checkpoints" / "diffusion_pendulum.pt"))
    parser.add_argument("--sac-checkpoint", default=str(ROOT / "checkpoints" / "sac_pendulum.pt"))
    parser.add_argument("--samples-per-state", type=int, default=16)
    parser.add_argument(
        "--max-states",
        type=int,
        default=2000,
        help="Subsample the test set for a fast diagnostic; <=0 uses every state.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-prefix", default="diffusion_pendulum_diagnostics")
    args = parser.parse_args()

    if args.samples_per_state < 1:
        raise ValueError("--samples-per-state must be >= 1")

    _ = load_config(args.config)  # validates that the intended config exists
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data = load_transition_batch(Path(args.dataset))
    total_states = len(data)
    if args.max_states > 0 and args.max_states < total_states:
        indices = np.sort(rng.choice(total_states, size=args.max_states, replace=False))
    else:
        indices = np.arange(total_states)

    obs_np = data.obs[indices].astype(np.float32)
    dataset_actions = data.actions[indices].astype(np.float32)

    mlp = load_mlp_policy(Path(args.mlp_checkpoint), device)
    diffusion, diffusion_world_model = load_diffusion_policy(
        Path(args.diffusion_checkpoint), device
    )
    sac_agent, _ = build_sac_agent_from_checkpoint(
        Path(args.sac_checkpoint), device=device, load_critics=False
    )

    mlp_predictions: list[np.ndarray] = []
    diffusion_single: list[np.ndarray] = []
    diffusion_mean: list[np.ndarray] = []
    diffusion_std: list[np.ndarray] = []
    diffusion_best_sq: list[np.ndarray] = []

    for start in range(0, len(indices), args.batch_size):
        end = min(start + args.batch_size, len(indices))
        obs = torch.as_tensor(obs_np[start:end], dtype=torch.float32, device=device)
        target = torch.as_tensor(dataset_actions[start:end], dtype=torch.float32, device=device)
        with torch.no_grad():
            mlp_action = mlp(obs)
            condition = (
                diffusion_world_model.encode(obs)
                if diffusion_world_model is not None
                else obs
            )
            samples = diffusion.sample_many(
                condition, num_samples=args.samples_per_state
            )
            mean_action = samples.mean(dim=1)
            std_action = samples.std(dim=1, unbiased=False)
            squared = torch.mean((samples - target[:, None, :]) ** 2, dim=-1)
            best_squared = torch.min(squared, dim=1).values

        mlp_predictions.append(mlp_action.cpu().numpy())
        diffusion_single.append(samples[:, 0, :].cpu().numpy())
        diffusion_mean.append(mean_action.cpu().numpy())
        diffusion_std.append(std_action.cpu().numpy())
        diffusion_best_sq.append(best_squared.cpu().numpy())

    mlp_pred = np.concatenate(mlp_predictions, axis=0)
    diff_single = np.concatenate(diffusion_single, axis=0)
    diff_mean = np.concatenate(diffusion_mean, axis=0)
    diff_std = np.concatenate(diffusion_std, axis=0)
    diff_best_sq = np.concatenate(diffusion_best_sq, axis=0)

    # The offline dataset intentionally contains stochastic SAC actions + extra
    # action noise. Comparing against deterministic SAC separates dataset noise
    # from diffusion sampling noise.
    sac_teacher = np.stack(
        [sac_agent.act(obs, deterministic=True) for obs in obs_np], axis=0
    ).astype(np.float32)

    low = diffusion.action_low.detach().cpu().numpy().reshape(1, -1)
    high = diffusion.action_high.detach().cpu().numpy().reshape(1, -1)

    metrics: dict[str, float] = {
        "num_states": float(len(indices)),
        "samples_per_state": float(args.samples_per_state),
        "dataset_action_std": float(np.mean(np.std(dataset_actions, axis=0))),
        "dataset_vs_sac_teacher_mse": _mse(dataset_actions, sac_teacher),
        "dataset_vs_sac_teacher_mae": _mae(dataset_actions, sac_teacher),
        "mlp_vs_dataset_mse": _mse(mlp_pred, dataset_actions),
        "mlp_vs_dataset_mae": _mae(mlp_pred, dataset_actions),
        "mlp_vs_sac_teacher_mse": _mse(mlp_pred, sac_teacher),
        "mlp_vs_sac_teacher_mae": _mae(mlp_pred, sac_teacher),
        "diffusion_single_vs_dataset_mse": _mse(diff_single, dataset_actions),
        "diffusion_single_vs_dataset_mae": _mae(diff_single, dataset_actions),
        "diffusion_mean_vs_dataset_mse": _mse(diff_mean, dataset_actions),
        "diffusion_mean_vs_dataset_mae": _mae(diff_mean, dataset_actions),
        "diffusion_best_of_k_vs_dataset_mse": float(np.mean(diff_best_sq)),
        "diffusion_single_vs_sac_teacher_mse": _mse(diff_single, sac_teacher),
        "diffusion_single_vs_sac_teacher_mae": _mae(diff_single, sac_teacher),
        "diffusion_mean_vs_sac_teacher_mse": _mse(diff_mean, sac_teacher),
        "diffusion_mean_vs_sac_teacher_mae": _mae(diff_mean, sac_teacher),
        "diffusion_within_state_action_std": float(np.mean(diff_std)),
        "diffusion_single_saturation_rate": _saturation_rate(diff_single, low, high),
        "diffusion_mean_saturation_rate": _saturation_rate(diff_mean, low, high),
    }

    print("Diffusion behavior-cloning diagnostics")
    print(f"states={len(indices)}, K={args.samples_per_state}, device={device}")
    print("\nDataset stochasticity relative to deterministic SAC teacher:")
    print(f"  action MSE: {metrics['dataset_vs_sac_teacher_mse']:.6f}")
    print(f"  action MAE: {metrics['dataset_vs_sac_teacher_mae']:.6f}")
    print("\nMLP BC:")
    print(f"  vs dataset action MSE: {metrics['mlp_vs_dataset_mse']:.6f}")
    print(f"  vs SAC teacher MSE:    {metrics['mlp_vs_sac_teacher_mse']:.6f}")
    print("\nDiffusion BC:")
    print(f"  single sample vs dataset MSE: {metrics['diffusion_single_vs_dataset_mse']:.6f}")
    print(f"  mean-of-K vs dataset MSE:     {metrics['diffusion_mean_vs_dataset_mse']:.6f}")
    print(f"  best-of-K vs dataset MSE:     {metrics['diffusion_best_of_k_vs_dataset_mse']:.6f}")
    print(f"  single sample vs SAC MSE:     {metrics['diffusion_single_vs_sac_teacher_mse']:.6f}")
    print(f"  mean-of-K vs SAC MSE:         {metrics['diffusion_mean_vs_sac_teacher_mse']:.6f}")
    print(f"  within-state sample std:       {metrics['diffusion_within_state_action_std']:.6f}")
    print(f"  single saturation rate:        {100.0 * metrics['diffusion_single_saturation_rate']:.2f}%")
    print(f"  mean-K saturation rate:        {100.0 * metrics['diffusion_mean_saturation_rate']:.2f}%")

    run_dir = ROOT / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / f"{args.output_prefix}.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])

    predictions_path = run_dir / f"{args.output_prefix}_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        action_dim = dataset_actions.shape[1]
        header = ["dataset_index", *[f"obs_{i}" for i in range(obs_np.shape[1])]]
        for dim in range(action_dim):
            header += [
                f"dataset_action_{dim}",
                f"sac_teacher_{dim}",
                f"mlp_{dim}",
                f"diff_single_{dim}",
                f"diff_mean_{dim}",
                f"diff_std_{dim}",
            ]
        writer.writerow(header)
        for row_index, dataset_index in enumerate(indices):
            row: list[float | int] = [int(dataset_index), *[float(x) for x in obs_np[row_index]]]
            for dim in range(action_dim):
                row += [
                    float(dataset_actions[row_index, dim]),
                    float(sac_teacher[row_index, dim]),
                    float(mlp_pred[row_index, dim]),
                    float(diff_single[row_index, dim]),
                    float(diff_mean[row_index, dim]),
                    float(diff_std[row_index, dim]),
                ]
            writer.writerow(row)

    if dataset_actions.shape[1] == 1:
        target = dataset_actions[:, 0]
        lo = float(min(target.min(), mlp_pred[:, 0].min(), diff_mean[:, 0].min()))
        hi = float(max(target.max(), mlp_pred[:, 0].max(), diff_mean[:, 0].max()))
        fig = plt.figure(figsize=(6.5, 5.5))
        ax = fig.add_subplot(111)
        ax.scatter(target, mlp_pred[:, 0], s=10, alpha=0.35, label="MLP BC")
        ax.scatter(target, diff_mean[:, 0], s=10, alpha=0.35, label=f"Diffusion mean K={args.samples_per_state}")
        ax.plot([lo, hi], [lo, hi], linestyle="--", label="ideal")
        ax.set_xlabel("Dataset action")
        ax.set_ylabel("Predicted action")
        ax.set_title("Behavior-cloning action prediction")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        scatter_path = run_dir / f"{args.output_prefix}_scatter.png"
        fig.savefig(scatter_path, dpi=160)
        plt.close(fig)

        fig = plt.figure(figsize=(6.5, 4.5))
        ax = fig.add_subplot(111)
        ax.hist(diff_std[:, 0], bins=40)
        ax.set_xlabel("Diffusion within-state action std")
        ax.set_ylabel("Count")
        ax.set_title("Conditional diffusion sampling variability")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        std_path = run_dir / f"{args.output_prefix}_sample_std.png"
        fig.savefig(std_path, dpi=160)
        plt.close(fig)
        print(f"Saved scatter:     {scatter_path}")
        print(f"Saved std figure:  {std_path}")

    print(f"Saved metrics:     {summary_path}")
    print(f"Saved predictions: {predictions_path}")


if __name__ == "__main__":
    main()
