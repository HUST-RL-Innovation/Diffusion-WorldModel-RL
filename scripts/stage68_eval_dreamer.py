"""Evaluate a DreamerV1-lite actor with online RSSM posterior encoding."""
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

from envs import infer_env_spec, reset_env, step_env_full
from envs.task_registry import PENDULUM_OOD_TASKS, TASKS, make_task_env
from models.stage65 import LatentRSSM
from models.stage68 import LatentActorCritic

DEFAULT_TASKS = ("pendulum",) + PENDULUM_OOD_TASKS


def load(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    w = ckpt["world"]
    world = LatentRSSM(w["obs_dim"], w["action_dim"], deter_dim=w["deter_dim"],
                       latent_dim=w["latent_dim"], hidden_dim=w["hidden_dim"]).to(device)
    world.load_state_dict(w["model_state_dict"]); world.eval()
    actor = LatentActorCritic(ckpt["latent_dim"], ckpt["action_dim"], hidden=ckpt["hidden"],
                              action_low=tuple(ckpt["action_low"]), action_high=tuple(ckpt["action_high"])).to(device)
    actor.load_state_dict(ckpt["actor"]); actor.eval()
    return world, actor


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--seeds", default="43,44,45")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=120000)
    p.add_argument("--checkpoint", default="checkpoints/stage68/dreamer_s{seed}.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs/stage68/eval")
    args = p.parse_args(argv)
    device = torch.device(args.device); torch.set_num_threads(1)
    for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
        world, actor = load(ROOT / args.checkpoint.format(seed=seed), device)
        for task in [x.strip() for x in args.tasks.split(",") if x.strip()]:
            spec = TASKS[task]
            env = make_task_env(task, seed=seed)
            env_spec = infer_env_spec(env)
            low = np.asarray(env_spec.action_low, dtype=np.float32)
            high = np.asarray(env_spec.action_high, dtype=np.float32)
            out = ROOT / args.out_root / task / f"s{seed}"
            if out.exists():
                env.close(); print("skip", out); continue
            rows = []
            try:
                for ep in range(args.episodes):
                    reset_seed = args.seed_start + ep
                    random.seed(seed * 100000 + ep * 17 + 531)
                    np.random.seed(seed * 100000 + ep * 17 + 531)
                    torch.manual_seed(seed * 100000 + ep * 17 + 531)
                    state = reset_env(env, seed=reset_seed)
                    h, z, a_prev = world.init_state(1, device)
                    ret = 0.0; length = 0
                    while True:
                        obs_t = torch.as_tensor(state, dtype=torch.float32, device=device).reshape(1, -1)
                        h, z_sample, post, _, _, _ = world.observe_step(h, z, a_prev, obs_t, torch.zeros_like(a_prev))
                        z = post.mean
                        with torch.no_grad():
                            action, _ = actor.act(torch.cat([h, z], dim=-1), deterministic=True)
                        act = action[0].detach().cpu().numpy()
                        state, reward, terminated, truncated, _ = step_env_full(env, np.clip(act, low, high))
                        a_prev = torch.as_tensor(act, dtype=torch.float32, device=device).reshape(1, -1)
                        ret += float(reward); length += 1
                        if terminated or truncated:
                            break
                    rows.append({"task": task, "policy": "dreamer_v1", "seed": seed, "episode": ep,
                                 "reset_seed": reset_seed, "return": ret, "length": length})
            finally:
                env.close()
            out.mkdir(parents=True, exist_ok=True)
            with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            returns = np.asarray([r["return"] for r in rows])
            summary = {"task": task, "policy": "dreamer_v1", "seed": seed, "episodes": args.episodes,
                       "mean_return": float(returns.mean()), "std_return": float(returns.std(ddof=1)),
                       "median_return": float(np.median(returns)),
                       "lt_minus_500": int((returns < -500).sum()),
                       "lt_minus_1000": int((returns < -1000).sum())}
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[stage68] {task}/dreamer/s{seed}: mean={summary['mean_return']:.1f} "
                  f"median={summary['median_return']:.1f} tail500={summary['lt_minus_500']}/{args.episodes}", flush=True)


if __name__ == "__main__":
    main()
