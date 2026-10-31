"""Train a small deterministic policy on Stage6.5 RSSM latents (latent BC)."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class LatentPolicy(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 256,
                 action_low: tuple[float, ...] = (-2.0,), action_high: tuple[float, ...] = (2.0,)):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.net = nn.Sequential(
            nn.Linear(self.latent_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, self.action_dim),
        )
        self.register_buffer("low", torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer("high", torch.tensor(action_high, dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(z)) * (self.high - self.low) / 2 + (self.high + self.low) / 2


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-latents", required=True)
    p.add_argument("--val-latents", default=None,
                   help="validation split for checkpoint selection; recommended")
    p.add_argument("--test-latents", required=True,
                   help="independent test split; never used for model selection")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train = np.load(ROOT / args.train_latents)
    test = np.load(ROOT / args.test_latents)
    if args.val_latents:
        val_data = np.load(ROOT / args.val_latents)
        zv = torch.as_tensor(val_data["latent"], dtype=torch.float32, device=device)
        av = torch.as_tensor(val_data["actions"], dtype=torch.float32, device=device)
        selection_split = "val"
    else:
        # Legacy fallback: old checkpoints used test for selection.  The
        # corrected experiment always passes --val-latents.
        zv = torch.as_tensor(test["latent"], dtype=torch.float32, device=device)
        av = torch.as_tensor(test["actions"], dtype=torch.float32, device=device)
        selection_split = "test_legacy"
    z = torch.as_tensor(train["latent"], dtype=torch.float32, device=device)
    a = torch.as_tensor(train["actions"], dtype=torch.float32, device=device)
    zt = torch.as_tensor(test["latent"], dtype=torch.float32, device=device)
    at = torch.as_tensor(test["actions"], dtype=torch.float32, device=device)
    model = LatentPolicy(z.shape[1], a.shape[1], hidden=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    best = float("inf")
    best_test_mse = None
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        ids = rng.integers(0, len(z), size=args.batch_size)
        pred = model(z[ids])
        loss = F.mse_loss(pred, a[ids])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 500 == 0 or step == args.steps:
            with torch.no_grad():
                val = F.mse_loss(model(zv), av).item()
                test_mse = F.mse_loss(model(zt), at).item()
            if val < best:
                best = val
                best_test_mse = test_mse
                torch.save({"model_state_dict": model.state_dict(), "latent_dim": int(z.shape[1]),
                            "action_dim": int(a.shape[1]), "hidden": args.hidden,
                            "action_low": model.low.cpu().numpy(), "action_high": model.high.cpu().numpy(),
                            "val_mse": val, "test_mse": test_mse, "selection_split": selection_split,
                            "step": step}, out)
            print(f"[stage67] step={step} train={loss.item():.5f} val={val:.5f} test={test_mse:.5f}", flush=True)
    (out.parent / (out.stem + "_summary.json")).write_text(
        json.dumps({"selection_split": selection_split, "best_val_mse": best,
                    "test_mse_at_best": best_test_mse, "checkpoint": str(out.relative_to(ROOT))}, indent=2),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()
