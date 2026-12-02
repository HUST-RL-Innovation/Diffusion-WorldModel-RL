"""Mixed proposal: SAC planner candidates + a small diffusion candidate set.

Candidate 0 is the deterministic SAC action.  SAC candidates use trust_sac;
diffusion candidates use a separate trust_diff around candidate 0.  All
candidates are scored by the same frozen world model + terminal Q.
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

from envs import infer_env_spec, reset_env, step_env_full, make_env_from_config
from models.diffusion import ConditionalMLPDenoiser, GaussianDiffusionPolicy
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble
from models.stage5.policy import imagined_value


def load_diff(path, device):
    c = torch.load(path, map_location=device, weights_only=False); cfg = c["config"]
    d = ConditionalMLPDenoiser(action_dim=int(c["action_dim"]), condition_dim=int(c["obs_dim"]),
                               time_dim=int(cfg["denoiser"]["time_dim"]),
                               hidden_dim=int(cfg["denoiser"]["hidden_dim"])).to(device)
    p = GaussianDiffusionPolicy(denoiser=d, action_dim=int(c["action_dim"]),
                                num_steps=int(cfg["policy"]["num_diffusion_steps"]),
                                action_low=c["action_low"], action_high=c["action_high"]).to(device)
    p.load_state_dict(c["policy_state_dict"]); p.eval(); return p


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--sac-candidates", type=int, default=4)
    p.add_argument("--diff-candidates", type=int, default=4)
    p.add_argument("--trust-sac", type=float, default=0.25)
    p.add_argument("--trust-diff", type=float, default=0.5)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=150000)
    p.add_argument("--out-root", default="runs/stage100/mixed_proposal")
    args = p.parse_args(argv)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed); torch.set_num_threads(1)
    device = "cpu"
    teacher = build_sac_agent_from_checkpoint(ROOT / "checkpoints/stage74/sac_lunar_s43.pt", device=device)[0]
    world = ResidualWorldModelEnsemble.from_checkpoint(str(ROOT / f"checkpoints/stage75/lunar_world_s{args.seed}.pt"), device=device)
    diff = load_diff(ROOT / f"checkpoints/stage74/diffusion_lunar_s{args.seed}.pt", device)
    low = torch.as_tensor(teacher.actor.action_low, dtype=torch.float32)
    high = torch.as_tensor(teacher.actor.action_high, dtype=torch.float32)
    env = make_env_from_config({"id": "LunarLanderContinuous-v3", "horizon": 1000}, seed=args.seed)
    spec = infer_env_spec(env)
    tag = f"sac{args.sac_candidates}_diff{args.diff_candidates}_ts{args.trust_sac:g}_td{args.trust_diff:g}"
    out = ROOT / args.out_root / tag / f"s{args.seed}"
    if out.exists():
        print("skip", out.relative_to(ROOT)); return
    rows = []
    try:
        for ep in range(args.episodes):
            reset_seed = args.seed_start + ep
            random.seed(args.seed * 100000 + ep * 31 + 23); np.random.seed(args.seed * 100000 + ep * 31 + 23); torch.manual_seed(args.seed * 100000 + ep * 31 + 23)
            obs = reset_env(env, seed=reset_seed); ret = 0.0; length = 0; done = False
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
                with torch.no_grad():
                    sac_a, _ = teacher.actor.sample(obs_t.repeat(args.sac_candidates, 1), deterministic=True, with_logprob=False)
                    sac_a = sac_a.reshape(1, args.sac_candidates, -1)
                    noise = torch.randn_like(sac_a) * 0.25 * (high - low)
                    noise[:, 0] = 0.0
                    sac_a = (sac_a + noise).clamp(min=low, max=high)
                    diff_a = diff.sample_many(obs_t, num_samples=args.diff_candidates)
                    all_a = torch.cat([sac_a, diff_a], dim=1)[0]  # [N,2]
                    base = sac_a[0, 0:1]  # [1,2]
                    dist = (all_a - base).abs().amax(dim=-1)
                    valid = torch.ones(len(all_a), dtype=torch.bool)
                    valid[args.sac_candidates:] = dist[args.sac_candidates:] <= args.trust_diff + 1e-7
                    valid[:args.sac_candidates] = dist[:args.sac_candidates] <= args.trust_sac + 1e-7
                    valid[0] = True
                    rep = obs_t.repeat(len(all_a), 1)
                    vals, _ = imagined_value(rep, all_a, world, teacher, 0.99, args.horizon, 1.0,
                                             bootstrap_weight=args.alpha)
                    vals = vals.masked_fill(~valid, -torch.inf)
                    action = all_a[int(vals.argmax().item())].numpy()
                obs, reward, terminated, truncated, _ = step_env_full(env, np.clip(action, spec.action_low, spec.action_high))
                done = bool(terminated or truncated); ret += float(reward); length += 1
            rows.append({"seed": args.seed, "sac_candidates": args.sac_candidates,
                         "diff_candidates": args.diff_candidates, "trust_sac": args.trust_sac,
                         "trust_diff": args.trust_diff, "episode": ep, "reset_seed": reset_seed,
                         "return": ret, "length": length})
    finally:
        env.close()
    for _ in range(3):
        try:
            out.mkdir(parents=True, exist_ok=True); break
        except FileExistsError:
            if out.is_dir(): break
    with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    returns = np.asarray([r["return"] for r in rows])
    summary = {"seed": args.seed, "sac_candidates": args.sac_candidates,
               "diff_candidates": args.diff_candidates, "trust_sac": args.trust_sac,
               "trust_diff": args.trust_diff, "episodes": args.episodes,
               "mean_return": float(returns.mean()), "median_return": float(np.median(returns)),
               "success_rate": float((returns >= 200).mean()), "tail500": int((returns < -500).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage100] {tag} s={args.seed} mean={summary['mean_return']:.1f} "
          f"succ={summary['success_rate']:.0%}", flush=True)


if __name__ == "__main__":
    main()
