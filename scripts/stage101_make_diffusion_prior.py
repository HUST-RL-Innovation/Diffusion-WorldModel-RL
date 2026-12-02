"""Precompute Stage5 diffusion actions on the Pendulum offline dataset."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.sac.checkpoint import build_sac_agent_from_checkpoint
from scripts.stage5_train_diffusion import load_trained_policy


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data", default="data/stage64/pendulum/quality_100/train.npz")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    teacher, _ = build_sac_agent_from_checkpoint(ROOT / "checkpoints/hybrid/offline_stable_offline.pt", device=args.device)
    diff = load_trained_policy(ROOT / f"checkpoints/stage5/replicas/{args.seed}/diffusion_rl.pt", {}, teacher, torch.device(args.device))
    obs = np.load(ROOT / args.data)["obs"]
    out = []
    for start in range(0, len(obs), 2048):
        batch = torch.as_tensor(obs[start:start + 2048], dtype=torch.float32)
        with torch.no_grad():
            a = diff.sample_many(batch, num_samples=1)[:, 0].numpy()
        out.append(a)
    actions = np.concatenate(out).astype(np.float32)
    path = ROOT / args.out; path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, actions=actions)
    print(f"[stage101] wrote {path.relative_to(ROOT)} shape={actions.shape}")


if __name__ == "__main__":
    main()
