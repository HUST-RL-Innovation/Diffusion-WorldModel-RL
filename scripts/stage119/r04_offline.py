"""R04: offline re-scoring of fixed F/L actions with independent W' and Q'.

No simulator return from seeds 60-83 is read.  The 256 validation states per
task are sampled from the fixed offline splits; two fixed noise pools per state
are shared across the eight evaluated model seeds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def setup(repo: Path):
    prior = repo / "runs/stage115_local_rank_20261212"
    for p in reversed([str(repo), str(prior / "code"), str(repo / "scripts/stage115"), str(HERE)]):
        if p not in sys.path:
            sys.path.insert(0, p)


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_actor(repo, path):
    from scripts.stage105_walker_audit import load_iql
    return load_iql(path)


def load_proposal(repo, path):
    from scripts.stage105_walker_audit import load_diff
    return load_diff(path)


def load_world(repo, path):
    from models.stage5 import ResidualWorldModelEnsemble
    return ResidualWorldModelEnsemble.from_checkpoint(str(path), device="cpu")


def load_fqe_local(path):
    from stage113_train_fqe import load_fqe
    return load_fqe(path)


def adapter(actor, q):
    from scripts.stage105_walker_audit import TeacherAdapter
    return SimpleNamespace(actor=TeacherAdapter(actor), q1=q.q1, q2=q.q2)


def score(world, q, actor, obs, actions):
    from models.stage5.policy import imagined_value
    state = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1).repeat(len(actions), 1)
    action = torch.as_tensor(actions, dtype=torch.float32)
    with torch.no_grad():
        s, _ = imagined_value(state, action, world, adapter(actor, q), 0.99, 2, 1.0)
    assert s.shape == (len(actions),) and torch.isfinite(s).all()
    return s


def offline_states(repo, task):
    """Select 256 validation rows at in-episode steps 5..99, sorted by row."""
    data = (repo / "data/stage104/walker2d/val.npz" if task == "walker"
            else repo / "runs/stage115_local_rank_20261212/hopper/val.npz")
    with np.load(data, allow_pickle=False) as d:
        obs = np.asarray(d["obs"], dtype=np.float32)
        episodes = np.asarray(d["episode_ids"]).reshape(-1)
    steps = np.empty(len(episodes), dtype=np.int32)
    last, step = None, -1
    for i, ep in enumerate(episodes):
        if ep != last:
            step = 0; last = ep
        else:
            step += 1
        steps[i] = step
    valid = np.flatnonzero((steps >= 5) & (steps <= 99))
    assert valid.size > 0
    rng = np.random.default_rng([120, 0 if task == "walker" else 1])
    chosen = np.sort(rng.choice(valid, size=256, replace=False))
    return obs, chosen, steps, data, episodes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--base-run", required=True)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)
    setup(Path(args.repo))
    repo, run_dir = Path(args.repo), Path(args.run_dir)
    models_dir = Path(args.models_dir)
    base_run = Path(args.base_run)
    out = Path(args.out_dir) if args.out_dir else run_dir / "summary"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    all_pool_rows, pred_rows, state_rows = [], [], []
    manifests = {}
    for task in ("hopper", "walker"):
        obs_all, chosen, steps_all, data_path, episodes = offline_states(repo, task)
        code = 0 if task == "walker" else 1
        manifests[f"val_{task}"] = {"path": str(data_path), "sha256": sha256(data_path)}
        for row in chosen:
            state_rows.append({"task": task, "row": int(row), "episode": int(episodes[row]),
                               "step": int(steps_all[row]),
                               "noise_pool0": int(np.random.default_rng([120, code, int(row), 0]).integers(0, np.iinfo(np.int64).max)),
                               "noise_pool1": int(np.random.default_rng([120, code, int(row), 1]).integers(0, np.iinfo(np.int64).max))})
        for seed in range(52, 60):
            label = f"{task}_s{seed}"
            actor = load_actor(repo, models_dir / f"iql_{label}.pt")
            proposal = load_proposal(repo, models_dir / f"diff_{label}.pt")
            world = load_world(repo, models_dir / f"world_{label}.pt")
            q = load_fqe_local(models_dir / f"fqe_{label}.pt")
            world_p = load_world(repo, run_dir / "models" / f"world_prime_{label}.pt")
            q_p = load_fqe_local(run_dir / "models" / f"fqe_prime_{label}.pt")
            manifests[f"base_{label}"] = {
                "actor": sha256(models_dir / f"iql_{label}.pt"),
                "proposal": sha256(models_dir / f"diff_{label}.pt"),
                "world": sha256(models_dir / f"world_{label}.pt"),
                "fqe": sha256(models_dir / f"fqe_{label}.pt"),
            }
            manifests[f"prime_{label}"] = {
                "world_prime": sha256(run_dir / "models" / f"world_prime_{label}.pt"),
                "fqe_prime": sha256(run_dir / "models" / f"fqe_prime_{label}.pt"),
            }
            agg = {k: [] for k in ("same", "w", "q", "wq", "direct")}
            identical = 0
            for row in chosen:
                obs = obs_all[int(row)]
                for pool_idx in (0, 1):
                    noise = int(np.random.default_rng([120, code, int(row), pool_idx]).integers(
                        0, np.iinfo(np.int64).max))
                    torch.manual_seed(noise)
                    with torch.no_grad():
                        pool = proposal.sample_many(
                            torch.as_tensor(obs, dtype=torch.float32).view(1, -1),
                            num_samples=32)[0]
                    assert pool.shape == (32, 6 if task == "walker" else 3)
                    anchor = np.asarray(actor.act(obs), dtype=np.float32)
                    d2 = ((pool - torch.as_tensor(anchor, dtype=torch.float32)).square().sum(1))
                    near = torch.argsort(d2, stable=True)[:4].numpy()
                    s_orig = score(world, q, actor, obs, pool)
                    idx_f = int(s_orig.argmax())
                    idx_l = int(near[int(s_orig[near].argmax())])
                    a_f = pool[idx_f].numpy()
                    a_l = pool[idx_l].numpy()
                    if idx_f == idx_l:
                        identical += 1
                    pair = torch.as_tensor(np.stack([a_f, a_l]), dtype=torch.float32)
                    vals = {
                        "same": score(world, q, actor, obs, pair).numpy(),
                        "w": score(world_p, q, actor, obs, pair).numpy(),
                        "q": score(world, q_p, actor, obs, pair).numpy(),
                        "wq": score(world_p, q_p, actor, obs, pair).numpy(),
                    }
                    qp = q_p(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1).repeat(2, 1), pair)
                    vals["direct"] = qp.detach().numpy()
                    diffs = {k: float(v[0] - v[1]) for k, v in vals.items()}
                    for k, v in diffs.items():
                        agg[k].append(v)
                    all_pool_rows.append({
                        "task": task, "seed": seed, "row": int(row), "pool": pool_idx,
                        "noise_seed": noise, "idx_f": idx_f, "idx_l": idx_l,
                        "identical": int(idx_f == idx_l),
                        **{f"g_{k}": v for k, v in diffs.items()},
                    })
            g = {k: float(np.mean(v)) for k, v in agg.items()}
            pred_rows.append({
                "task": task, "seed": seed, "n": len(agg["wq"]),
                "identical_rate": identical / len(agg["wq"]),
                "g_same": g["same"], "g_w": g["w"], "g_q": g["q"],
                "g_wq": g["wq"], "g_direct": g["direct"],
                "choose_wq": "F" if g["wq"] > 0 else "L",
                "choose_w": "F" if g["w"] > 0 else "L",
                "choose_q": "F" if g["q"] > 0 else "L",
                "choose_direct": "F" if g["direct"] > 0 else "L",
            })
            print(task, seed, {k: round(v, 3) for k, v in g.items()}, flush=True)
    with (out / "offline_pools.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_pool_rows[0])); w.writeheader(); w.writerows(all_pool_rows)
    with (out / "offline_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pred_rows[0])); w.writeheader(); w.writerows(pred_rows)
    with (out / "offline_states.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(state_rows[0])); w.writeheader(); w.writerows(state_rows)
    manifest = {
        "task_codes": {"walker": 0, "hopper": 1},
        "states_per_task": 256, "pools_per_state": 2,
        "design": "W' seed 20000+s; Q' fit_seed 10000+s; actor frozen; no new-simulator returns",
        "files": manifests,
        "sha256": {
            "offline_pools.csv": sha256(out / "offline_pools.csv"),
            "offline_predictions.csv": sha256(out / "offline_predictions.csv"),
            "offline_states.csv": sha256(out / "offline_states.csv"),
        },
    }
    (out / "offline_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
