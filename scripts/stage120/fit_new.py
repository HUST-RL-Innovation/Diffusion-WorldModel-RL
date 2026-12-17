"""R05 fit wrapper mapped by fit index 0-143 (new seeds 60-83)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


def job_for(index: int):
    assert 0 <= index < 144, index
    role = ("actor_fqe", "world", "diff")[index // 48]
    j = index % 48
    task = "walker" if j < 24 else "hopper"
    seed = 60 + j % 24
    return role, task, seed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--run-dir", required=True)
    args = p.parse_args(argv)
    repo, run = Path(args.repo), Path(args.run_dir)
    role, task, seed = job_for(args.index)
    label = f"{task}_s{seed}"
    data = ("data/stage104/walker2d" if task == "walker" else "runs/stage115_local_rank_20261212/hopper")
    folder = run / "models"
    cfg_dir = run / "configs"; cfg_dir.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    src = {"actor_fqe": "stage107_iql_walker_s43",
           "world": "stage104_world_walker_s43",
           "diff": "stage104_diffusion_bc_walker_s43"}[role]
    cfg = yaml.safe_load((repo / "configs" / f"{src}.yaml").read_text())
    cfg.update(seed=seed, data={"train": data + "/train.npz", "val": data + "/val.npz"},
               output_dir=str((folder / f"{role}_{label}").relative_to(repo)))
    dim = 6 if task == "walker" else 3
    extra = []
    if role == "world":
        cfg["world_model"]["checkpoint"] = str((folder / f"world_{label}.pt").relative_to(repo))
        script = "stage5_train_model.py"
    elif role == "actor_fqe":
        cfg.update(action_low=[-1.0] * dim, action_high=[1.0] * dim,
                   output=str((folder / f"iql_{label}.pt").relative_to(repo)))
        script = "stage76_train_iql.py"
    else:
        cfg.pop("output_dir")
        cfg.update(env={"id": "Walker2d-v5" if task == "walker" else "Hopper-v5", "horizon": 1000},
                   data={"dataset_dir": data})
        cfg["training"].update(checkpoint_dir=str((folder).relative_to(repo)),
                               checkpoint_name=f"diff_{label}.pt")
        script = "train_policy.py"
        extra = ["--run-name", str((folder / f"diff_{label}").relative_to(repo / "runs"))]
    path = cfg_dir / f"{role}_{label}.yaml"
    with path.open("x") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    def train(script_path, *cmd_args):
        subprocess.run([sys.executable, "-u", str(script_path), *cmd_args], cwd=repo, check=True)
    train("scripts/" + script, "--config", str(path), "--device", "cpu", *extra)
    if role == "actor_fqe":
        actor = folder / f"iql_{label}.pt"
        out = folder / f"fqe_{label}.pt"
        train(repo / "runs/stage115_local_rank_20261212/code/stage113_train_fqe.py",
              "--repo", str(repo), "--seed", str(seed),
              "--actor-path", str(actor.relative_to(repo)), "--dataset-dir", data,
              "--policy", "iql", "--fit-seed", str(seed), "--steps", "30000",
              "--threads", "1", "--out", str(out))
    meta = {"index": args.index, "role": role, "task": task, "seed": seed,
            "config": str(path), "output": str(folder / f"{role}_{label}.pt")}
    (run / "fit").mkdir(exist_ok=True)
    (run / "fit" / f"{args.index:03d}_{role}_{label}.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
