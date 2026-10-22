"""Stage6.5: train a latent RSSM on Pendulum offline data.

The model sees sequences of (obs_t, action_t, reward_t) and learns:
  posterior q(z_t | h_t, obs_t), prior p(z_t | h_t), decoder, reward head.
Validation uses a fixed set of held-out sequence windows.  Checkpoints and
logs are isolated under checkpoints/stage65 and runs/stage65.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stage65 import LatentRSSM
from utils import load_config, load_transition_batch


def episode_index(episode_ids: np.ndarray) -> list[np.ndarray]:
    groups: dict[int, list[int]] = {}
    for i, e in enumerate(episode_ids):
        groups.setdefault(int(e), []).append(i)
    return [np.asarray(v, dtype=np.int64) for _, v in sorted(groups.items())]


def sample_sequences(
    data,
    episodes: list[np.ndarray],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = [e for e in episodes if len(e) >= seq_len]
    if not valid:
        raise ValueError("no episode is long enough for seq_len")
    picks = rng.integers(0, len(valid), size=batch_size)
    obs, act, rew = [], [], []
    for pick in picks:
        ep = valid[int(pick)]
        start = int(rng.integers(0, len(ep) - seq_len + 1))
        ids = ep[start : start + seq_len]
        obs.append(data.obs[ids])
        act.append(data.actions[ids])
        rew.append(data.rewards[ids])
    return (
        torch.as_tensor(np.stack(obs), dtype=torch.float32),
        torch.as_tensor(np.stack(act), dtype=torch.float32),
        torch.as_tensor(np.stack(rew), dtype=torch.float32),
    )


def fixed_validation_batches(data, episodes, seq_len: int, n: int, seed: int):
    rng = np.random.default_rng(seed)
    valid = [e for e in episodes if len(e) >= seq_len]
    batches = []
    for _ in range(n):
        ep = valid[int(rng.integers(0, len(valid)))]
        start = int(rng.integers(0, len(ep) - seq_len + 1))
        ids = ep[start : start + seq_len]
        batches.append(
            (
                torch.as_tensor(data.obs[ids], dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(data.actions[ids], dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(data.rewards[ids], dtype=torch.float32).unsqueeze(0),
            )
        )
    return batches


@torch.no_grad()
def validation_loss(model, batches, beta: float, free_bits: float) -> dict[str, float]:
    total = {"loss": 0.0, "recon": 0.0, "reward": 0.0, "kl": 0.0}
    for obs, act, rew in batches:
        _, info = model.sequence_loss(obs, act, rew, beta=beta, free_bits=free_bits)
        for k in total:
            total[k] += info[k]
    return {k: v / len(batches) for k, v in total.items()}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    wm = cfg["world_model"]
    seed = int(cfg.get("seed", 43))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if args.smoke:
        cfg["output_dir"] = f"runs/stage65_smoke/{cfg.get('quality', 'q')}/s{seed}"
        wm["steps"] = 5
        wm["eval_every"] = 2
        wm["val_windows"] = 2
    train = load_transition_batch(ROOT / cfg["data"]["train"])
    val = load_transition_batch(ROOT / cfg["data"]["val"])
    if train.episode_ids is None or val.episode_ids is None:
        raise ValueError("episode_ids required for sequence training")
    train_eps = episode_index(train.episode_ids)
    val_eps = episode_index(val.episode_ids)

    model = LatentRSSM(
        int(train.obs.shape[1]),
        int(train.actions.shape[1]),
        deter_dim=int(wm["deter_dim"]),
        latent_dim=int(wm["latent_dim"]),
        hidden_dim=int(wm["hidden_dim"]),
    ).to(device)
    obs_t = torch.as_tensor(train.obs, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(train.actions, dtype=torch.float32, device=device)
    rew_t = torch.as_tensor(train.rewards, dtype=torch.float32, device=device)
    model.fit_statistics(obs_t, act_t, rew_t)

    opt = torch.optim.Adam(model.parameters(), lr=float(wm["lr"]))
    rng = np.random.default_rng(seed + 17)
    val_batches = fixed_validation_batches(
        val, val_eps, int(wm["seq_len"]), int(wm["val_windows"]), seed + 101
    )

    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = ROOT / wm["checkpoint"]
    if ckpt_path.exists():
        raise FileExistsError(f"refusing to overwrite {ckpt_path}")
    log_path = out / "training.csv"
    if log_path.exists():
        raise FileExistsError(f"refusing to overwrite {log_path}")

    fields = ["step", "train_loss", "train_recon", "train_reward", "train_kl", "val_loss", "val_recon", "val_reward", "val_kl", "beta"]
    best = float("inf")
    with log_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for step in range(1, int(wm["steps"]) + 1):
            obs, act, rew = sample_sequences(
                train, train_eps, int(wm["batch_size"]), int(wm["seq_len"]), rng
            )
            obs, act, rew = obs.to(device), act.to(device), rew.to(device)
            beta = float(wm["beta"]) * min(1.0, step / max(1, int(wm["kl_warmup"])))
            loss, info = model.sequence_loss(obs, act, rew, beta=beta, free_bits=float(wm["free_bits"]))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(wm.get("clip_grad", 10.0)))
            opt.step()
            if step == 1 or step % int(wm["eval_every"]) == 0 or step == int(wm["steps"]):
                val_info = validation_loss(model, val_batches, beta, float(wm["free_bits"]))
                row = {
                    "step": step,
                    "train_loss": info["loss"],
                    "train_recon": info["recon"],
                    "train_reward": info["reward"],
                    "train_kl": info["kl"],
                    "val_loss": val_info["loss"],
                    "val_recon": val_info["recon"],
                    "val_reward": val_info["reward"],
                    "val_kl": val_info["kl"],
                    "beta": beta,
                }
                writer.writerow(row)
                f.flush()
                print(
                    f"[stage65] step={step} train={info['loss']:.4f} val={val_info['loss']:.4f} "
                    f"recon={val_info['recon']:.4f} reward={val_info['reward']:.4f} kl={val_info['kl']:.4f}",
                    flush=True,
                )
                if val_info["loss"] < best:
                    best = val_info["loss"]
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.payload(step, val_info), ckpt_path)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps({"best_val_loss": best, "checkpoint": str(ckpt_path.relative_to(ROOT))}, indent=2),
        encoding="utf-8",
    )
    print(f"[stage65] best checkpoint: {ckpt_path.relative_to(ROOT)} (val={best:.4f})")


if __name__ == "__main__":
    main()
