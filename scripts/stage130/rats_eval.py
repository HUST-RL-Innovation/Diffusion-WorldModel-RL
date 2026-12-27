"""Stage 13.0 RATS evaluation: resolution-aware trust-region test-time search.

Implements the roadmap's core method:
  anchor + local trust-region Gaussian proposals + DDPM proposals;
  Filter-Before-Argmax using 5-member WM spread and done risk;
  5-member FQE mean/std; LCB = mean - beta*std; require LCB(a*) > UCB(anchor);
  event-triggered cooldown (default c=5).
No online calibration, no cap2.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

TASKS = ["walker", "hopper", "halfcheetah"]
ENVS = {"walker": "Walker2d-v5", "hopper": "Hopper-v5", "halfcheetah": "HalfCheetah-v5"}
SEEDS = list(range(84, 90))
RESET_BASE = 650000
PROTOCOLS = {"standard": (5, 16), "dense5": (5, 200), "dense1": (1, 1000)}


def setup(repo: Path):
    for p in [str(repo / "scripts/stage120"), str(repo / "scripts/stage130"),
              str(repo), str(repo / "scripts")]:
        if p not in sys.path:
            sys.path.insert(0, p)


class Store:
    def __init__(self, repo: Path, models_dir: Path, fqe_dir: Path, task: str, policy: str = "iql"):
        self.repo, self.policy = Path(repo), policy
        self.models_dir, self.fqe_dir, self.task, self.cache = Path(models_dir), Path(fqe_dir), task, {}

    def get(self, seed: int):
        if seed not in self.cache:
            from scripts.stage105_walker_audit import TeacherAdapter, load_diff
            from train_fqe_twin import load_actor
            from models.stage5 import ResidualWorldModelEnsemble
            from train_fqe_ensemble import load_fqe_ensemble
            label = f"{self.task}_s{seed}"
            actor_prefix = "iql" if self.policy == "iql" else "td3bc"
            actor, _ = load_actor(self.repo, seed, self.policy, self.models_dir / f"{actor_prefix}_{label}.pt")
            self.cache[seed] = type("M", (), {
                "actor": actor,
                "proposal": load_diff(self.models_dir / f"diff_{label}.pt"),
                "world": ResidualWorldModelEnsemble.from_checkpoint(
                    str(self.models_dir / f"world_done_{label}.pt"), device="cpu"),
                "fqe": load_fqe_ensemble(self.fqe_dir / f"fqe_{label}.pt", device="cpu"),
                "TeacherAdapter": TeacherAdapter,
            })()
        return self.cache[seed]


@torch.inference_mode()
def rats_step(model, obs, anchor, anchor_t, step_seed, cfg, beta, ddpm_used=0):
    """One RATS search decision. Returns (action, diagnostics, overridden)."""
    actor, proposal, world = model.actor, model.proposal, model.world

    # 1. Anchor + policy-aligned local trust-region + global diffusion proposals.
    torch.manual_seed(int(step_seed))
    cands = [anchor_t.view(1, -1)]
    if cfg["pool_mode"] in ("mix", "tr", "proj", "proj_only"):
        gen = torch.Generator().manual_seed(int(step_seed))
        for sigma in (0.05, 0.15):
            eps = torch.randn(cfg["k_local"], anchor_t.numel(), generator=gen) * sigma
            cands.append(torch.clamp(anchor_t.view(1, -1) + eps, -1.0, 1.0))
    if cfg["pool_mode"] in ("mix", "ddpm", "proj", "proj_only"):
        ddpm = proposal.sample_many(torch.as_tensor(obs, dtype=torch.float32).view(1, -1),
                                    num_samples=cfg["k_ddpm"])[0]
        if cfg["pool_mode"] in ("proj", "proj_only"):
            # Align DDPM directions while projecting them into the local trust region.
            disp = ddpm - anchor_t.view(1, -1)
            norm = disp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            ddpm = anchor_t.view(1, -1) + disp * torch.minimum(torch.ones_like(norm),
                                                               cfg["proj_radius"] / norm)
            ddpm = torch.clamp(ddpm, -1.0, 1.0)
        cands.append(ddpm)
    C = torch.cat(cands, dim=0)
    states = torch.as_tensor(obs, dtype=torch.float32).view(1, -1).repeat(len(C), 1)

    # 2. Batch WM safety metrics and ensemble-FQE statistics (single forward each).
    _, _, wm_spread, p_done = world.predict_with_done(states, C)
    mean_q, std_q, _ = model.fqe.q_stats(states, C)

    # 3. Filter-Before-Argmax: anchor always safe.
    if cfg["filter"] == "wm":
        safe = ((wm_spread <= cfg["kappa_s"] * wm_spread[0] + cfg["eps_s"])
                & (p_done <= p_done[0] + cfg["delta_d"]))
        safe[0] = True
    else:
        safe = torch.ones(len(C), dtype=torch.bool)
    lcb = mean_q - beta * std_q
    masked = torch.where(safe, lcb, torch.full_like(lcb, -1e9))
    best = int(masked.argmax())
    ucb_anchor = float(mean_q[0] + beta * std_q[0])
    n_local = 2 * cfg["k_local"] if cfg["pool_mode"] in ("mix", "tr", "proj", "proj_only") else 0
    origin = "anchor" if best == 0 else ("local" if best <= n_local else "ddpm")
    # Budget is exhausted when the best safe action is a DDPM candidate and no
    # DDPM authority remains.  Fallback can be the original anchor or the best
    # safe local-TR candidate (E5).
    if origin == "ddpm" and ddpm_used >= cfg["ddpm_budget"]:
        if cfg.get("budget_fallback", "anchor") == "local" and n_local > 0:
            local_idx = torch.arange(1, n_local + 1, device=lcb.device)
            local_lcb = torch.where(safe[local_idx], lcb[local_idx], torch.full_like(lcb[local_idx], -1e9))
            if float(local_lcb.max()) > ucb_anchor + cfg["eps_q"]:
                best = int(local_idx[local_lcb.argmax()])
                origin = "local"
            else:
                best = 0; origin = "anchor"
        else:
            best = 0; origin = "anchor"

    # 4. Dimensionless Z-score resolution test: LCB(a*) > UCB(a_B).
    z = float((mean_q[best] - mean_q[0]) / (std_q[best] + std_q[0] + 1e-6))
    mean_gain = float(mean_q[best] - mean_q[0])
    overridden = bool(best != 0 and float(lcb[best]) > ucb_anchor + cfg["eps_q"])
    sel = C[best] if overridden else anchor_t
    action = sel.detach().numpy()
    diag = {
        "z": z, "mean_gain": mean_gain, "best_idx": best, "override": overridden,
        "safe_frac": float(safe.float().mean()), "lcb_best": float(lcb[best]),
        "ucb_anchor": ucb_anchor, "wm_ratio": float(wm_spread[best] / max(float(wm_spread[0]), 1e-9)),
        "pd_diff": float(p_done[best] - p_done[0]),
        "sel_dist": float((sel - anchor_t).norm()), "origin": origin,
    }
    return action, diag, overridden, origin


def run_arm(env, store, variant, beta, seed, reset, start, stride, interventions, cfg):
    name = variant
    model = store.get(seed)
    actor = model.actor
    obs, _ = env.reset(seed=reset)
    noise = np.random.default_rng([seed, reset]).integers(0, np.iinfo(np.int64).max, 1000)
    rewards = []; term = trunc = False; calls = overrides = skipped = ddpm_overrides = 0; cooldown_left = 0
    events = []
    acc = {"z": [], "mean_gain": [], "safe_frac": [], "wm_ratio": [], "pd_diff": [], "sel_dist": []}
    for t in range(1000):
        anchor = np.asarray(actor.act(obs), dtype=np.float32)
        action = anchor
        rel = t - start
        if name != "B" and 0 <= rel and rel % stride == 0:
            k = rel // stride
            if k < interventions:
                if cooldown_left > 0:
                    cooldown_left -= 1; skipped += 1
                else:
                    a, d, ov, origin = rats_step(model, obs, anchor, torch.from_numpy(anchor), noise[t], cfg, beta,
                                                 ddpm_used=ddpm_overrides)
                    if ov and origin == "ddpm" and ddpm_overrides >= cfg["ddpm_budget"]:
                        ov = False; a = anchor
                        d["override_suppressed"] = True
                    action = a; calls += 1
                    for key in acc:
                        acc[key].append(d[key])
                    if ov:
                        overrides += 1; cooldown_left = cfg["cooldown"]
                        if origin == "ddpm":
                            ddpm_overrides += 1
                    if cfg["store_events"]:
                        events.append({"t": t, "k": k, **d})
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        if term or trunc:
            break
    assert term or trunc
    rec = {"variant": name, "beta": beta, "return": float(sum(rewards)), "length": len(rewards),
           "terminated": bool(term), "truncated": bool(trunc), "calls": calls,
           "overrides": overrides, "override_rate": overrides / calls if calls else 0.0,
           "ddpm_overrides": ddpm_overrides, "cooldown_skipped": skipped}
    rec.update({f"mean_{k}": (float(np.mean(v)) if v else None) for k, v in acc.items()})
    rec["z_vals"] = [float(x) for x in acc["z"]] if cfg["store_events"] else None
    if cfg["store_events"]:
        rec["events"] = events
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--fqe-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--protocol", choices=tuple(PROTOCOLS), default="standard")
    p.add_argument("--index", type=int, required=True, help="0-47 for dev 6 seeds x2 tasks x4 shards")
    p.add_argument("--seed-base", type=int, default=84)
    p.add_argument("--half", type=int, default=6)
    p.add_argument("--policy", choices=("iql", "td3bc"), default="iql")
    p.add_argument("--task", choices=TASKS, default=None, help="evaluate one task only; index maps seeds x4 shards")
    p.add_argument("--betas", default="0.5,1.0,1.5,2.0")
    p.add_argument("--cooldown", type=int, default=5)
    p.add_argument("--pool-mode", choices=("mix", "tr", "ddpm", "proj", "proj_only"), default="mix")
    p.add_argument("--tag", default="RATS")
    p.add_argument("--filter", choices=("wm", "none"), default="wm")
    p.add_argument("--kappa-s", type=float, default=1.05)
    p.add_argument("--delta-d", type=float, default=1e-5)
    p.add_argument("--eps-s", type=float, default=1e-5)
    p.add_argument("--eps-q", type=float, default=1e-6)
    p.add_argument("--k-local", type=int, default=8)
    p.add_argument("--k-ddpm", type=int, default=16)
    p.add_argument("--proj-radius", type=float, default=0.30)
    p.add_argument("--ddpm-budget", type=int, default=10**6)
    p.add_argument("--budget-fallback", choices=("anchor", "local"), default="anchor")
    args = p.parse_args(argv)
    setup(args.repo)
    m = args.index // 4; shard = args.index % 4
    if args.task is not None:
        assert 0 <= m < args.half
        task = args.task
    else:
        assert 0 <= args.index < args.half * 2 * 4
        task = "walker" if m < args.half else "hopper"; m = m % args.half
    seed = args.seed_base + (m % args.half)
    store = Store(args.repo, args.models_dir, args.fqe_dir, task, args.policy)
    env = gym.make(ENVS[task])
    stride, interventions = PROTOCOLS[args.protocol]
    import re
    betas = [float(x) for x in re.split(r"[,:]", args.betas) if x.strip()]
    cfg = {"pool_mode": args.pool_mode, "filter": args.filter, "kappa_s": args.kappa_s,
           "delta_d": args.delta_d, "eps_s": args.eps_s, "eps_q": args.eps_q,
           "cooldown": args.cooldown, "k_local": args.k_local, "k_ddpm": args.k_ddpm,
           "proj_radius": args.proj_radius,
           "ddpm_budget": args.ddpm_budget,
           "budget_fallback": args.budget_fallback,
           "store_events": args.protocol == "standard"}
    resets = list(range(RESET_BASE, RESET_BASE + 64))[shard * 16: shard * 16 + 16]
    dest = args.out_dir / "raw" / f"rats_{args.protocol}_{task}_s{seed}_sh{shard}.jsonl.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with gzip.open(dest.with_suffix(".partial"), "xt", compresslevel=4) as f:
        for reset in resets:
            start = int(np.random.default_rng([114, reset]).integers(5, 25))
            for beta in betas:
                variant = f"{args.tag}_b{beta:g}"
                z = run_arm(env, store, variant, beta, seed, reset, start, stride, interventions, cfg)
                params = {k: cfg[k] for k in ("pool_mode", "filter", "kappa_s", "delta_d",
                                              "eps_s", "eps_q", "cooldown", "k_local", "k_ddpm")}
                params["proj_radius"] = cfg["proj_radius"]
                params["ddpm_budget"] = cfg["ddpm_budget"]
                params["budget_fallback"] = cfg["budget_fallback"]
                params.update({"betas": betas, "tag": args.tag, "seed_base": args.seed_base,
                               "half": args.half, "protocol": args.protocol})
                f.write(json.dumps({"task": task, "seed": seed, "reset": reset, "start": start,
                                    "protocol": args.protocol, "params": params,
                                    **z}, allow_nan=False, separators=(",", ":")) + "\n")
            # base arm once
            z = run_arm(env, store, "B", None, seed, reset, start, stride, interventions, cfg)
            f.write(json.dumps({"task": task, "seed": seed, "reset": reset, "start": start,
                                "protocol": args.protocol, "params": {"base": True}, **z},
                               allow_nan=False, separators=(",", ":")) + "\n")
    env.close(); dest.with_suffix(".partial").replace(dest)
    print(json.dumps({"task": task, "seed": seed, "shard": shard, "protocol": args.protocol}))


if __name__ == "__main__":
    main()
