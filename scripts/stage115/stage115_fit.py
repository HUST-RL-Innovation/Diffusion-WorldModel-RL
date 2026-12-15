"""Reuse the project's actor, diffusion and FQE training code in isolated run directories."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import yaml

TASKS = {"walker": ("Walker2d-v5", 6), "hopper": ("Hopper-v5", 3)}
TARGETS = (46, 47, 48)
SOURCES = (43, 44, 45)
REFITS = (101, 102, 103)


def actor_models(repo, run, task, seed):
    env, dim = TASKS[task]
    data = "data/stage104/walker2d" if task == "walker" else str(run / "hopper")
    name = f"{task}_s{seed}"
    prefix = run / "models"
    actor = yaml.safe_load((repo / "configs/stage107_iql_walker_s43.yaml").read_text())
    actor.update(seed=seed, data={"train": f"{data}/train.npz", "val": f"{data}/val.npz"},
                 action_low=[-1.0] * dim, action_high=[1.0] * dim,
                 output=str(prefix / f"iql_{name}.pt"), output_dir=str(prefix / name))
    proposal = yaml.safe_load((repo / "configs/stage104_diffusion_bc_walker_s43.yaml").read_text())
    proposal.update(seed=seed, env={"id": env, "horizon": 1000}, data={"dataset_dir": data})
    proposal["training"].update(checkpoint_dir=str(prefix), checkpoint_name=f"diff_{name}.pt")
    for kind, cfg, script in (("iql", actor, "stage76_train_iql.py"),
                              ("diff", proposal, "train_policy.py")):
        config = prefix / f"{kind}_{name}.yaml"
        with config.open("x") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        command = [sys.executable, "-u", f"scripts/{script}", "--config", str(config), "--device", "cpu"]
        if kind == "diff":
            command.extend(["--run-name", str(prefix.relative_to("runs") / f"diff_{name}")])
        subprocess.run(command, cwd=repo, check=True)
    return data, actor["output"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--task", choices=(*TASKS, "refit"), required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    run = args.run.resolve().relative_to(repo)
    if run.parts[0] != "runs" or args.index < 0:
        parser.error("Expected an isolated run under runs/ and a nonnegative index")
    if args.task == "refit":
        source = SOURCES[args.index // len(REFITS)]
        fit_seed = REFITS[args.index % len(REFITS)]
        actor = f"checkpoints/stage107/iql_walker_s{source}.pt"
        data = "data/stage104/walker2d"
        name = f"refit_s{source}_f{fit_seed}"
    else:
        source = TARGETS[args.index]
        fit_seed = source
        name = f"{args.task}_s{source}"
        data, actor = actor_models(repo, run, args.task, source)
    trainer = Path(__file__).resolve().with_name("stage113_train_fqe.py")
    checkpoint = run / "models" / f"fqe_{name}.pt"
    subprocess.run([sys.executable, "-u", str(trainer), "--repo", str(repo), "--seed", str(source),
                    "--actor-path", actor, "--dataset-dir", data, "--fit-seed", str(fit_seed),
                    "--steps", "30000", "--threads", "1", "--out", str(checkpoint)], cwd=repo, check=True)


if __name__ == "__main__":
    main()
