"""Train latent-conditioned diffusion with Q / imagined / anchor objectives.

This is a genuine latent-diffusion fusion objective, not only a condition swap:
  condition = normalized RSSM h+z
  BC + Q(s, a) + imagined world-model value + SAC anchor
where Q/world/anchor operate in observation space and the diffusion policy is
still conditioned on latent state.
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
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble
from models.stage5.policy import differentiable_ddpm, imagined_value
from utils import load_config


def build_policy(ckpt, device):
    cfg = ckpt["config"]
    denoiser = ConditionalMLPDenoiser(action_dim=int(ckpt["action_dim"]), condition_dim=int(ckpt["latent_dim"]),
                                      time_dim=int(cfg["denoiser"]["time_dim"]),
                                      hidden_dim=int(cfg["denoiser"]["hidden_dim"])).to(device)
    policy = GaussianDiffusionPolicy(denoiser=denoiser, action_dim=int(ckpt["action_dim"]),
                                     num_steps=int(cfg["policy"]["num_diffusion_steps"]),
                                     action_low=ckpt["action_low"], action_high=ckpt["action_high"]).to(device)
    policy.load_state_dict(ckpt["policy_state_dict"])
    mean = ckpt.get("latent_mean"); std = ckpt.get("latent_std")
    if mean is not None:
        mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        std = torch.as_tensor(std, dtype=torch.float32, device=device)
    return policy, mean, std


def fusion_loss(policy, cond, obs, act, world, teacher, gamma, horizon,
                bc_w=1.0, q_w=0.25, imagine_w=0.1, anchor_w=0.5, unc_w=1.0):
    bc = policy.training_loss(cond, act)
    actions = differentiable_ddpm(policy, cond)
    q = torch.minimum(teacher.q1(obs, actions), teacher.q2(obs, actions))
    q_loss = -q.mean() / q.detach().std(unbiased=False).clamp_min(1.0)
    imagined, _ = imagined_value(obs, actions, world, teacher, gamma=gamma, horizon=horizon,
                                 uncertainty_weight=unc_w)
    imag_loss = -imagined.mean() / imagined.detach().std(unbiased=False).clamp_min(1.0)
    with torch.no_grad():
        teacher_a, _ = teacher.actor.sample(obs, deterministic=True, with_logprob=False)
    anchor = torch.nn.functional.mse_loss((actions - teacher_a) / policy.action_scale,
                                          torch.zeros_like(actions))
    total = bc_w * bc + q_w * q_loss + imagine_w * imag_loss + anchor_w * anchor
    return total, {"bc": float(bc), "q_loss": float(q_loss), "imagine": float(imag_loss),
                   "anchor": float(anchor), "q": float(q.mean()), "imagined": float(imagined.mean())}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device)
    train = np.load(ROOT / cfg["data"]["train"])
    z = torch.as_tensor(train["latent"], dtype=torch.float32, device=device)
    obs = torch.as_tensor(train["obs"], dtype=torch.float32, device=device)
    act = torch.as_tensor(train["actions"], dtype=torch.float32, device=device)
    init = torch.load(ROOT / cfg["initial_checkpoint"], map_location=device, weights_only=False)
    policy, mean, std = build_policy(init, device)
    if mean is None:
        mean = z.mean(0, keepdim=True); std = z.std(0, keepdim=True).clamp_min(1e-6)
    policy.train()
    teacher = build_sac_agent_from_checkpoint(ROOT / cfg["teacher"], device=device)[0]
    world = ResidualWorldModelEnsemble.from_checkpoint(str(ROOT / cfg["world"]), device=device)
    opt = torch.optim.Adam(policy.parameters(), lr=float(cfg["training"]["lr"]))
    rng = np.random.default_rng(seed)
    steps = int(cfg["training"]["steps"]); batch = int(cfg["training"]["batch_size"])
    out = ROOT / cfg["output"]; out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    log = ROOT / cfg["output_dir"] / "training.csv"; log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", newline="", encoding="utf-8") as f:
        fields = ["step", "loss", "bc", "q_loss", "imagine", "anchor", "q", "imagined"]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for step in range(1, steps + 1):
            ids = torch.as_tensor(rng.integers(0, len(z), size=batch), dtype=torch.long)
            cond = (z[ids] - mean) / std
            loss, info = fusion_loss(
                policy, cond, obs[ids], act[ids], world, teacher,
                gamma=float(cfg["training"]["gamma"]), horizon=int(cfg["training"]["horizon"]),
                bc_w=float(cfg["training"]["bc_weight"]), q_w=float(cfg["training"]["q_weight"]),
                imagine_w=float(cfg["training"]["imagine_weight"]),
                anchor_w=float(cfg["training"]["anchor_weight"]),
            )
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0); opt.step()
            if step % 250 == 0 or step == steps:
                writer.writerow({"step": step, "loss": float(loss), **info}); f.flush()
                print(f"[stage75] {step}/{steps} loss={float(loss):.3f} bc={info['bc']:.3f} "
                      f"q={info['q']:.2f} anchor={info['anchor']:.3f}", flush=True)
    torch.save({"policy_state_dict": policy.state_dict(), "config": cfg,
                "latent_dim": int(z.shape[1]), "action_dim": int(act.shape[1]),
                "action_low": np.asarray(cfg["policy"]["action_low"]),
                "action_high": np.asarray(cfg["policy"]["action_high"]),
                "latent_mean": None if mean is None else mean.cpu().numpy(),
                "latent_std": None if std is None else std.cpu().numpy(),
                "step": steps}, out)
    print(f"[stage75] saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
