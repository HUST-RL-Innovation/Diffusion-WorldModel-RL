"""Train a DreamerV1-lite actor-critic on the Stage6.5 RSSM.

World model: initialize from a Stage6.5 checkpoint, optionally fine-tune on
sequences, then freeze.  Actor/critic: latent imagination with lambda-returns.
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
from models.stage68 import LatentActorCritic, imagine_rollout
from utils import load_config, load_transition_batch


def episode_index(ids):
    groups = {}
    for i, e in enumerate(ids):
        groups.setdefault(int(e), []).append(i)
    return [np.asarray(v, dtype=np.int64) for _, v in sorted(groups.items())]


def sample_sequences(data, eps, batch, seq_len, rng):
    valid = [e for e in eps if len(e) >= seq_len]
    picks = rng.integers(0, len(valid), size=batch)
    obs, act, rew = [], [], []
    for p in picks:
        ep = valid[int(p)]
        start = int(rng.integers(0, len(ep) - seq_len + 1))
        ids = ep[start:start + seq_len]
        obs.append(data.obs[ids]); act.append(data.actions[ids]); rew.append(data.rewards[ids])
    return (torch.as_tensor(np.stack(obs), dtype=torch.float32),
            torch.as_tensor(np.stack(act), dtype=torch.float32),
            torch.as_tensor(np.stack(rew), dtype=torch.float32))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 43))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    train = load_transition_batch(ROOT / cfg["data"]["train"])
    eps = episode_index(train.episode_ids)
    world = LatentRSSM.from_checkpoint(str(ROOT / cfg["world"]["checkpoint"]), device=device)
    for p_ in world.parameters():
        p_.requires_grad_(True)
    world.train()
    actor = LatentActorCritic(
        int(world.deter_dim + world.latent_dim), int(world.action_dim),
        hidden=int(cfg["actor"]["hidden"]),
        action_low=tuple(cfg["actor"]["action_low"]), action_high=tuple(cfg["actor"]["action_high"]),
    ).to(device)
    init_path = cfg["actor"].get("init_checkpoint")
    if init_path:
        # Optional behavior prior: initialize the actor MLP from latent BC.
        init = torch.load(ROOT / str(init_path), map_location=device, weights_only=False)
        source = init["model_state_dict"]
        mapped = {k.replace("net.", "actor."): v for k, v in source.items()
                  if k.startswith("net.") and not k.startswith(("net.4.", "net.5."))}
        # Latent BC has one output head; Dreamer has mean+log_std.  Copy the
        # mean half and leave log_std at its random initialization.
        if "net.4.weight" in source:
            w = actor.actor[4].weight.data
            w[: int(init["action_dim"])] = source["net.4.weight"]
        if "net.4.bias" in source:
            b = actor.actor[4].bias.data
            b[: int(init["action_dim"])] = source["net.4.bias"]
        missing, unexpected = actor.load_state_dict(mapped, strict=False)
        print(f"[stage68] actor init from {init_path}; missing={list(missing)} unexpected={list(unexpected)}", flush=True)
    wm_opt = torch.optim.Adam(world.parameters(), lr=float(cfg["world"]["lr"]))
    ac_opt = torch.optim.Adam(actor.parameters(), lr=float(cfg["actor"]["lr"]))
    rng = np.random.default_rng(seed + 17)
    seq_len, batch = int(cfg["world"]["seq_len"]), int(cfg["world"]["batch_size"])
    wm_steps = 10 if args.smoke else int(cfg["world"]["steps"])
    ac_steps = 10 if args.smoke else int(cfg["actor"]["steps"])
    horizon = int(cfg["actor"]["horizon"])
    beta, free_bits = float(cfg["world"]["beta"]), float(cfg["world"]["free_bits"])
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / cfg["output"]
    if ckpt.exists():
        raise FileExistsError(ckpt)
    log_path = out / "training.csv"
    if log_path.exists():
        raise FileExistsError(log_path)
    fields = ["phase", "step", "loss", "recon", "reward", "kl", "return_mean", "value_mean",
              "reward_mean", "entropy", "actor_loss", "critic_loss", "bc_loss"]
    with log_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for step in range(1, wm_steps + 1):
            obs, act, rew = sample_sequences(train, eps, batch, seq_len, rng)
            obs, act, rew = obs.to(device), act.to(device), rew.to(device)
            loss, info = world.sequence_loss(obs, act, rew, beta=beta, free_bits=free_bits)
            wm_opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(world.parameters(), 10.0); wm_opt.step()
            if step % 250 == 0 or step == wm_steps:
                row = {"phase": "world", "step": step, "loss": info["loss"], "recon": info["recon"],
                       "reward": info["reward"], "kl": info["kl"]}
                writer.writerow(row); f.flush()
                print(f"[stage68] world {step}/{wm_steps} loss={info['loss']:.4f}", flush=True)
        for p_ in world.parameters():
            p_.requires_grad_(False)
        world.eval()
        for step in range(1, ac_steps + 1):
            obs, act, rew = sample_sequences(train, eps, batch, seq_len, rng)
            obs, act = obs.to(device), act.to(device)
            with torch.no_grad():
                h_seq, z_seq = world.encode_sequence_state(obs, act)
                h, z = h_seq[:, -1], z_seq[:, -1]
            actor_loss, critic_loss, info = imagine_rollout(
                world, actor, h, z, horizon=horizon,
                gamma=float(cfg["actor"]["gamma"]), lam=float(cfg["actor"]["lambda"]),
                mode=str(cfg["actor"].get("mode", "reinforce")),
            )
            bc_coef = float(cfg["actor"].get("bc_coef", 0.0))
            if bc_coef > 0:
                with torch.no_grad():
                    target_action = act[:, -1]
                pred_action, _ = actor.act(torch.cat([h, z], dim=-1), deterministic=True)
                bc_loss = torch.nn.functional.mse_loss(pred_action, target_action)
            else:
                bc_loss = torch.zeros((), device=device)
            ac_opt.zero_grad(set_to_none=True)
            (actor_loss + critic_loss + bc_coef * bc_loss).backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            ac_opt.step()
            if step % 250 == 0 or step == ac_steps:
                row = {"phase": "actor", "step": step, "actor_loss": float(actor_loss),
                       "critic_loss": float(critic_loss), "bc_loss": float(bc_loss), **info}
                writer.writerow(row); f.flush()
                print(f"[stage68] actor {step}/{ac_steps} ret={info['return_mean']:.2f} "
                      f"actor={float(actor_loss):.4f} critic={float(critic_loss):.4f}", flush=True)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"world": world.payload(), "actor": actor.state_dict(),
                "latent_dim": int(world.deter_dim + world.latent_dim),
                "action_dim": int(world.action_dim), "hidden": int(cfg["actor"]["hidden"]),
                "action_low": list(cfg["actor"]["action_low"]),
                "action_high": list(cfg["actor"]["action_high"]),
                "config": cfg, "seed": seed}, ckpt)
    (out / "summary.json").write_text(json.dumps({"checkpoint": str(ckpt.relative_to(ROOT)), "seed": seed}, indent=2), encoding="utf-8")
    print(f"[stage68] saved {ckpt.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
