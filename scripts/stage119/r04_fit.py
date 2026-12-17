"""R04: train independent W' (five-member world) and Q' (FQE) evaluators."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

TASKS = ("hopper", "walker")


def job_for(index: int):
    assert 0 <= index < 32, index
    role = "world" if index < 16 else "fqe"
    j = index % 16
    task = "hopper" if j < 8 else "walker"
    seed = 52 + j % 8
    return role, task, seed


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--models-dir", required=True)
    args = p.parse_args(argv)
    repo, run_dir, base_models = Path(args.repo), Path(args.run_dir), Path(args.models_dir)
    role, task, seed = job_for(args.index)
    data = ("runs/stage115_local_rank_20261212/hopper" if task == "hopper"
            else "data/stage104/walker2d")
    models = run_dir / "models"; models.mkdir(parents=True, exist_ok=True)
    configs = run_dir / "configs"; configs.mkdir(parents=True, exist_ok=True)
    label = f"{task}_s{seed}"
    meta = {"role": role, "task": task, "seed": seed, "index": args.index}
    if role == "world":
        out = models / f"world_prime_{label}.pt"
        if out.exists():
            raise FileExistsError(out)
        cfg = yaml.safe_load((repo / "configs/stage104_world_walker_s43.yaml").read_text())
        cfg.update(seed=20000 + seed,
                   data={"train": f"{data}/train.npz", "val": f"{data}/val.npz"},
                   output_dir=str((models / f"world_prime_{label}").relative_to(repo))
                   if (models / f"world_prime_{label}").is_relative_to(repo) else str(models / f"world_prime_{label}"))
        cfg["world_model"]["checkpoint"] = str(out.relative_to(repo))
        cfg_path = configs / f"world_prime_{label}.yaml"
        yaml.safe_dump(cfg, cfg_path.open("x"), sort_keys=False)
        cmd = [sys.executable, "-u", "scripts/stage5_train_model.py",
               "--config", str(cfg_path), "--device", "cpu"]
        meta["config"] = str(cfg_path)
    else:
        out = models / f"fqe_prime_{label}.pt"
        if out.exists() or out.with_suffix(".csv").exists():
            raise FileExistsError(out)
        actor = base_models / f"iql_{label}.pt"
        cmd = [sys.executable, "-u", "runs/stage115_local_rank_20261212/code/stage113_train_fqe.py",
               "--repo", str(repo), "--seed", str(seed),
               "--actor-path", str(actor.relative_to(repo)),
               "--dataset-dir", data, "--policy", "iql",
               "--fit-seed", str(10000 + seed), "--steps", "30000",
               "--threads", "1", "--out", str(out)]
        meta["actor"] = str(actor)
    meta["cmd"] = cmd
    print(json.dumps(meta), flush=True)
    subprocess.run(cmd, cwd=repo, check=True)
    if not out.exists():
        raise RuntimeError(f"missing output {out}")
    meta["output"] = str(out)
    meta["sha256"] = sha256(out)
    (run_dir / "fit").mkdir(exist_ok=True)
    (run_dir / "fit" / f"{role}_{label}.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print("saved", out, meta["sha256"], flush=True)


if __name__ == "__main__":
    main()
