"""Train a diffusion-BC policy conditioned on RSSM latent states.

This is the first half of the "RSSM + diffusion" closed loop:
  offline RSSM posterior latent (h+z) -> diffusion policy -> online posterior
  encoding at evaluation.  It does not yet backpropagate through the RSSM.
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
from torch import optim

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from utils import load_config


def evaluate_loss(policy, z, a, batch_size, device):
    policy.eval(); total = 0.0; n = 0
    with torch.no_grad():
        for start in range(0, len(z), batch_size):
            end = min(start + batch_size, len(z))
            loss = policy.training_loss(z[start:end], a[start:end])
            total += float(loss) * (end - start); n += end - start
    policy.train()
    return total / n


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 43))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device)
    train = np.load(ROOT / cfg["data"]["train"])
    val = np.load(ROOT / cfg["data"]["val"])
    z = torch.as_tensor(train["latent"], dtype=torch.float32, device=device)
    a = torch.as_tensor(train["actions"], dtype=torch.float32, device=device)
    zv = torch.as_tensor(val["latent"], dtype=torch.float32, device=device)
    av = torch.as_tensor(val["actions"], dtype=torch.float32, device=device)
    latent_mean = latent_std = None
    if bool(cfg.get("normalize", False)):
        latent_mean = z.mean(dim=0, keepdim=True)
        latent_std = z.std(dim=0, keepdim=True).clamp_min(1e-6)
        z = (z - latent_mean) / latent_std
        zv = (zv - latent_mean) / latent_std
    dcfg = cfg["denoiser"]
    denoiser = ConditionalMLPDenoiser(
        action_dim=int(a.shape[1]), condition_dim=int(z.shape[1]),
        time_dim=int(dcfg.get("time_dim", 64)), hidden_dim=int(dcfg.get("hidden_dim", 256)),
    ).to(device)
    policy = GaussianDiffusionPolicy(
        denoiser=denoiser, action_dim=int(a.shape[1]),
        num_steps=int(cfg["policy"].get("num_diffusion_steps", 16)),
        action_low=cfg["policy"]["action_low"], action_high=cfg["policy"]["action_high"],
    ).to(device)
    opt = optim.Adam(policy.parameters(), lr=float(cfg["training"]["learning_rate"]))
    rng = np.random.default_rng(seed)
    steps = 10 if args.smoke else int(cfg["training"]["steps"])
    batch = int(cfg["training"]["batch_size"])
    out = ROOT / cfg["output"]
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    log_path = ROOT / cfg["output_dir"] / "training.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        raise FileExistsError(log_path)
    best = float("inf"); best_step = -1
    with log_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train", "val"]); writer.writeheader()
        for step in range(1, steps + 1):
            ids = rng.integers(0, len(z), size=batch)
            loss = policy.training_loss(z[ids], a[ids])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 250 == 0 or step == steps:
                val_loss = evaluate_loss(policy, zv, av, int(cfg["training"].get("eval_batch_size", 1024)), device)
                writer.writerow({"step": step, "train": float(loss), "val": val_loss}); f.flush()
                if val_loss < best:
                    best = val_loss; best_step = step
                    torch.save({"policy_state_dict": policy.state_dict(), "config": cfg,
                                "latent_dim": int(z.shape[1]), "action_dim": int(a.shape[1]),
                                "action_low": np.asarray(cfg["policy"]["action_low"]),
                                "action_high": np.asarray(cfg["policy"]["action_high"]),
                                "latent_mean": None if latent_mean is None else latent_mean.cpu().numpy(),
                                "latent_std": None if latent_std is None else latent_std.cpu().numpy(),
                                "best_val_loss": best, "best_step": best_step}, out)
                print(f"[stage72] {step}/{steps} train={float(loss):.5f} val={val_loss:.5f} best={best:.5f}", flush=True)
    (out.parent / (out.stem + "_summary.json")).write_text(
        json.dumps({"checkpoint": str(out.relative_to(ROOT)), "best_val_loss": best,
                    "best_step": best_step, "condition": "latent"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
