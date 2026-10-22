"""Export posterior latent sequences for downstream control/probing."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stage65 import LatentRSSM
from utils import load_transition_batch


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    device = torch.device(args.device)
    model = LatentRSSM.from_checkpoint(str(ROOT / args.checkpoint), device=device)
    data = load_transition_batch(ROOT / args.data)
    if data.episode_ids is None:
        raise ValueError("episode_ids required")
    latents, deters, zmeans, obs, act, rew, eps = [], [], [], [], [], [], []
    for episode in np.unique(data.episode_ids):
        mask = data.episode_ids == episode
        o = torch.as_tensor(data.obs[mask], dtype=torch.float32, device=device).unsqueeze(0)
        a = torch.as_tensor(data.actions[mask], dtype=torch.float32, device=device).unsqueeze(0)
        h, z = model.encode_sequence_state(o, a)
        h = h[0].detach().cpu().numpy()
        z = z[0].detach().cpu().numpy()
        latents.append(np.concatenate([h, z], axis=1))
        deters.append(h)
        zmeans.append(z)
        obs.append(data.obs[mask])
        act.append(data.actions[mask])
        rew.append(data.rewards[mask])
        eps.append(data.episode_ids[mask])
    out = ROOT / args.out
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        latent=np.concatenate(latents, axis=0).astype(np.float32),
        deter=np.concatenate(deters, axis=0).astype(np.float32),
        z_mean=np.concatenate(zmeans, axis=0).astype(np.float32),
        obs=np.concatenate(obs, axis=0).astype(np.float32),
        actions=np.concatenate(act, axis=0).astype(np.float32),
        rewards=np.concatenate(rew, axis=0).astype(np.float32),
        episode_ids=np.concatenate(eps, axis=0).astype(np.int64),
        latent_dim=np.asarray([latents[0].shape[1]], dtype=np.int64),
        note=np.asarray(["latent = concat(deter, z_mean); use this for downstream control"]),
    )
    print(f"[stage65] wrote {out.relative_to(ROOT)} transitions={sum(len(x) for x in latents)}")


if __name__ == "__main__":
    main()
