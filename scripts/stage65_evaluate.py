"""Stage6.5: evaluate latent RSSM open-loop prediction against the
observation-space ensemble baseline on identical test windows.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stage5 import ResidualWorldModelEnsemble
from models.stage65 import LatentRSSM
from utils import load_transition_batch


def episode_index(episode_ids: np.ndarray) -> list[np.ndarray]:
    groups: dict[int, list[int]] = {}
    for i, e in enumerate(episode_ids):
        groups.setdefault(int(e), []).append(i)
    return [np.asarray(v, dtype=np.int64) for _, v in sorted(groups.items())]


def windows(data, episodes, horizon: int, n: int, seed: int):
    rng = np.random.default_rng(seed)
    valid = [e for e in episodes if len(e) >= horizon + 1]
    out = []
    for _ in range(n):
        ep = valid[int(rng.integers(0, len(valid)))]
        start = int(rng.integers(0, len(ep) - horizon))
        ids = ep[start : start + horizon + 1]
        out.append(ids)
    return out


@torch.no_grad()
def rssm_rollout(model, obs0, actions):
    return model.rollout_prior(obs0, actions)


@torch.no_grad()
def ensemble_rollout(model, obs0, actions):
    state = obs0
    obs_pred, reward_pred = [], []
    for t in range(actions.shape[1]):
        state, reward, _ = model.predict(state, actions[:, t])
        obs_pred.append(state)
        reward_pred.append(reward)
    return torch.stack(obs_pred, dim=1), torch.stack(reward_pred, dim=1)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test-data", default="data/stage64/pendulum/quality_100/test.npz")
    p.add_argument("--ensemble", default=None)
    p.add_argument("--windows", type=int, default=100)
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--seed", type=int, default=20261022)
    p.add_argument("--quality", default="quality_100")
    p.add_argument("--train-seed", type=int, default=43)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    device = torch.device(args.device)
    data = load_transition_batch(ROOT / args.test_data)
    eps = episode_index(data.episode_ids)
    ids = windows(data, eps, args.horizon, args.windows, args.seed)
    obs0 = torch.as_tensor(
        np.stack([data.obs[x[0]] for x in ids]), dtype=torch.float32, device=device
    )
    actions = torch.as_tensor(
        np.stack([data.actions[x[: args.horizon]] for x in ids]), dtype=torch.float32, device=device
    )
    target_obs = torch.as_tensor(
        np.stack([data.obs[x[1 : args.horizon + 1]] for x in ids]), dtype=torch.float32, device=device
    )
    target_reward = torch.as_tensor(
        np.stack([data.rewards[x[: args.horizon]] for x in ids]), dtype=torch.float32, device=device
    )

    rows = []
    models = {"rssm": LatentRSSM.from_checkpoint(str(ROOT / args.checkpoint), device=device)}
    if args.ensemble:
        models["ensemble"] = ResidualWorldModelEnsemble.from_checkpoint(
            str(ROOT / args.ensemble), device=device
        )
    for name, model in models.items():
        if name == "rssm":
            pred_obs, pred_reward = rssm_rollout(model, obs0, actions)
        else:
            pred_obs, pred_reward = ensemble_rollout(model, obs0, actions)
        for h in sorted({1, 5, 10, 20, args.horizon}):
            if h > args.horizon:
                continue
            obs_mse = float(((pred_obs[:, :h] - target_obs[:, :h]) ** 2).mean().item())
            reward_mse = float(((pred_reward[:, :h] - target_reward[:, :h]) ** 2).mean().item())
            rows.append(
                {
                    "quality": args.quality,
                    "train_seed": args.train_seed,
                    "model": name,
                    "horizon": h,
                    "windows": args.windows,
                    "obs_mse": obs_mse,
                    "reward_mse": reward_mse,
                }
            )
    out = ROOT / (args.out or f"runs/stage65/eval/{args.quality}/s{args.train_seed}")
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "metrics.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[stage65] wrote {out.relative_to(ROOT)}")
    for row in rows:
        if row["model"] == "rssm":
            print(f"  H={row['horizon']}: obs_mse={row['obs_mse']:.3e} reward_mse={row['reward_mse']:.3e}")


if __name__ == "__main__":
    main()
