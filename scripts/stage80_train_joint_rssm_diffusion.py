"""End-to-end joint fine-tuning of RSSM and latent-conditioned diffusion BC.

The diffusion condition is the posterior h+z from the RSSM, and gradients from
the diffusion BC loss flow back into the RSSM.  World-model reconstruction,
reward and KL losses are optimized jointly.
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

from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.stage65 import LatentRSSM
from utils import load_config, load_transition_batch


def episode_index(ids):
    groups = {}
    for i, e in enumerate(ids):
        groups.setdefault(int(e), []).append(i)
    return [np.asarray(v, dtype=np.int64) for _, v in sorted(groups.items())]


def sample(data, eps, batch, seq_len, rng):
    valid = [e for e in eps if len(e) >= seq_len]
    obs, act, rew = [], [], []
    for p in rng.integers(0, len(valid), size=batch):
        ep = valid[int(p)]; start = int(rng.integers(0, len(ep) - seq_len + 1)); ids = ep[start:start + seq_len]
        obs.append(data.obs[ids]); act.append(data.actions[ids]); rew.append(data.rewards[ids])
    return (torch.as_tensor(np.stack(obs), dtype=torch.float32), torch.as_tensor(np.stack(act), dtype=torch.float32),
            torch.as_tensor(np.stack(rew), dtype=torch.float32))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    cfg = load_config(args.config); seed = int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device)
    data = load_transition_batch(ROOT / cfg["data"]["train"]); eps = episode_index(data.episode_ids)
    world = LatentRSSM.from_checkpoint(str(ROOT / cfg["world"]), device=device)
    for p_ in world.parameters():
        p_.requires_grad_(True)
    world.train()
    init = torch.load(ROOT / cfg["initial_policy"], map_location=device, weights_only=False)
    src = init["config"]
    den = ConditionalMLPDenoiser(action_dim=int(init["action_dim"]), condition_dim=int(init["latent_dim"]),
                                 time_dim=int(src["denoiser"]["time_dim"]),
                                 hidden_dim=int(src["denoiser"]["hidden_dim"])).to(device)
    policy = GaussianDiffusionPolicy(denoiser=den, action_dim=int(init["action_dim"]),
                                     num_steps=int(src["policy"]["num_diffusion_steps"]),
                                     action_low=init["action_low"], action_high=init["action_high"]).to(device)
    policy.load_state_dict(init["policy_state_dict"]); policy.train()
    mean = init.get("latent_mean"); std = init.get("latent_std")
    if mean is not None:
        mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        std = torch.as_tensor(std, dtype=torch.float32, device=device)
    opt = torch.optim.Adam([
        {"params": world.parameters(), "lr": float(cfg["training"]["world_lr"])},
        {"params": policy.parameters(), "lr": float(cfg["training"]["policy_lr"])},
    ])
    rng = np.random.default_rng(seed)
    steps = int(cfg["training"]["steps"]); batch = int(cfg["training"]["batch_size"]); seq = int(cfg["training"]["seq_len"])
    out = ROOT / cfg["output_dir"]; out.mkdir(parents=True, exist_ok=True)
    log = out / "training.csv"
    with log.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "world", "recon", "reward", "kl", "diffusion", "total"]); w.writeheader()
        for step in range(1, steps + 1):
            obs, act, rew = sample(data, eps, batch, seq, rng)
            obs, act, rew = obs.to(device), act.to(device), rew.to(device)
            wm_loss, info = world.sequence_loss(obs, act, rew, beta=float(cfg["training"]["beta"]),
                                                free_bits=float(cfg["training"]["free_bits"]))
            h, z = world.encode_sequence_state_grad(obs, act)
            cond = torch.cat([h, z], dim=-1).reshape(-1, h.shape[-1] + z.shape[-1])
            if mean is not None:
                cond = (cond - mean) / std
            diff_loss = policy.training_loss(cond, act.reshape(-1, act.shape[-1]))
            total = wm_loss + float(cfg["training"]["diffusion_weight"]) * diff_loss
            opt.zero_grad(set_to_none=True); total.backward()
            torch.nn.utils.clip_grad_norm_(list(world.parameters()) + list(policy.parameters()), 10.0)
            opt.step()
            if step % 100 == 0 or step == steps:
                w.writerow({"step": step, "world": float(wm_loss), "recon": info["recon"],
                            "reward": info["reward"], "kl": info["kl"], "diffusion": float(diff_loss),
                            "total": float(total)}); f.flush()
                print(f"[stage80] {step}/{steps} world={float(wm_loss):.3f} diff={float(diff_loss):.3f}", flush=True)
    world_path = ROOT / cfg["world_out"]; world_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(world.payload(step=steps), world_path)
    policy_path = ROOT / cfg["policy_out"]; policy_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"policy_state_dict": policy.state_dict(), "config": src,
                "latent_dim": int(init["latent_dim"]), "action_dim": int(init["action_dim"]),
                "action_low": init["action_low"], "action_high": init["action_high"],
                "latent_mean": None if mean is None else mean.cpu().numpy(),
                "latent_std": None if std is None else std.cpu().numpy(), "step": steps}, policy_path)
    (out / "summary.json").write_text(json.dumps({"world": cfg["world_out"], "policy": cfg["policy_out"],
                                                   "steps": steps}, indent=2), encoding="utf-8")
    print(f"[stage80] saved {world_path.relative_to(ROOT)} and {policy_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
