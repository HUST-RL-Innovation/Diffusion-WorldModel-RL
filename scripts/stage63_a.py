"""Stage6.3-A: matched training ablation for the Stage5 diffusion objective.

All variants start from the *same* Diffusion-BC checkpoint, use the same
offline data / frozen SAC / per-seed world model, and train for the same
4000 updates with the same batch size and learning rate.

Variants
--------
full_retrain : BC=1.0, anchor=0.5, Q=0.25, Imagine=0.10
bc_only      : BC=1.0, anchor=0,   Q=0,    Imagine=0
anchor_only  : BC=1.0, anchor=0.5, Q=0,    Imagine=0
no_anchor    : BC=1.0, anchor=0,   Q=0.25, Imagine=0.10
no_q         : BC=1.0, anchor=0.5, Q=0,    Imagine=0.10
no_imagine   : BC=1.0, anchor=0.5, Q=0.25, Imagine=0

This script only creates configs and dispatches the existing, unmodified
Stage5 training/evaluation entry points.  It refuses to overwrite outputs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)
VARIANTS = ("full_retrain", "bc_only", "anchor_only", "no_anchor", "no_q", "no_imagine")
# (bc_weight, anchor_weight, q_weight, imagined_weight)
WEIGHTS = {
    "full_retrain": (1.0, 0.5, 0.25, 0.10),
    "bc_only": (1.0, 0.0, 0.0, 0.0),
    "anchor_only": (1.0, 0.5, 0.0, 0.0),
    "no_anchor": (1.0, 0.0, 0.25, 0.10),
    "no_q": (1.0, 0.5, 0.0, 0.10),
    "no_imagine": (1.0, 0.5, 0.25, 0.0),
}
EVAL_SEED = 100000
EVAL_EPISODES = 100
POLICIES = ["sac", "diffusion_bc_ddpm", "diffusion_rl_ddpm", "wm_diffusion_rl"]


def config_path(variant: str, seed: int) -> Path:
    if variant not in VARIANTS or seed not in SEEDS:
        raise ValueError(f"invalid variant/seed: {variant}/{seed}")
    return ROOT / "configs" / f"stage63_a_{variant}_s{seed}.yaml"


def checkpoint_path(variant: str, seed: int) -> Path:
    return ROOT / f"checkpoints/stage63/a/{variant}/s{seed}/diffusion_rl.pt"


def run_dir(variant: str, seed: int) -> Path:
    return ROOT / f"runs/stage63/a/{variant}/s{seed}"


def build_config(variant: str, seed: int) -> dict:
    source = ROOT / "configs" / f"stage5_replica_s{seed}.yaml"
    if not source.is_file():
        raise FileNotFoundError(f"missing Stage5 replica config: {source}")
    cfg = copy.deepcopy(yaml.safe_load(source.read_text(encoding="utf-8")))
    if int(cfg["seed"]) != seed:
        raise ValueError(f"seed mismatch in {source}")
    if cfg["world_model"]["checkpoint"] != f"checkpoints/stage5/replicas/{seed}/world_ensemble.pt":
        raise ValueError(f"unexpected world checkpoint in {source}")
    if cfg["diffusion"]["initial_checkpoint"] != "checkpoints/diffusion_pendulum.pt":
        raise ValueError(f"unexpected BC init in {source}")

    bc, anchor, q, imagine = WEIGHTS[variant]
    t = cfg["diffusion"]["training"]
    t.update(
        steps=4000,
        batch_size=128,
        lr=1e-4,
        log_every=100,
        clip_grad=5.0,
        imagination_horizon=2,
        bc_weight=bc,
        q_weight=q,
        imagined_weight=imagine,
        anchor_weight=anchor,
        uncertainty_weight=1.0,
    )
    cfg["diffusion"]["checkpoint"] = str(checkpoint_path(variant, seed).relative_to(ROOT))
    cfg["output_dir"] = str(run_dir(variant, seed).relative_to(ROOT))
    pc = cfg["planner"]
    pc.update(candidates=4, horizon=2, score_mode="world_full", trust_radius=1.0)
    cfg["evaluation"].update(seed=EVAL_SEED, episodes=EVAL_EPISODES, policies=list(POLICIES))
    cfg["stage63"] = {
        "experiment": "A_matched_training_ablation",
        "variant": variant,
        "training_seed": seed,
        "matched_retrain": True,
        "bc_weight": bc,
        "anchor_weight": anchor,
        "q_weight": q,
        "imagined_weight": imagine,
        "eval_seed": EVAL_SEED,
        "eval_episodes": EVAL_EPISODES,
        "note": "all variants share BC init, data, teacher, world model, budget and eval seeds",
    }
    return cfg


def make_configs(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for variant in VARIANTS:
        for seed in SEEDS:
            path = config_path(variant, seed)
            cfg = build_config(variant, seed)
            expected = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
            if path.exists():
                existing = yaml.safe_load(path.read_text(encoding="utf-8"))
                if existing != cfg:
                    raise FileExistsError(f"existing config differs: {path}")
                print(f"[verified] {path.relative_to(ROOT)}")
            elif args.check:
                raise FileNotFoundError(f"missing config: {path}")
            else:
                path.write_text(expected, encoding="utf-8")
                print(f"[created] {path.relative_to(ROOT)}")


def select_task(index: int) -> tuple[str, int]:
    jobs = [(v, s) for v in VARIANTS for s in SEEDS]
    if index < 0 or index >= len(jobs):
        raise ValueError(f"task index must be 0..{len(jobs)-1}, got {index}")
    return jobs[index]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_provenance(cfg: dict, variant: str, seed: int, mode: str) -> None:
    out = run_dir(variant, seed)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("train_provenance.json" if mode == "train" else "eval_provenance.json")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    inputs = {
        "sac": ROOT / cfg["sac"]["checkpoint"],
        "bc_init": ROOT / cfg["diffusion"]["initial_checkpoint"],
        "world": ROOT / cfg["world_model"]["checkpoint"],
        "train_data": ROOT / cfg["data"]["train"],
        "val_data": ROOT / cfg["data"]["val"],
    }
    if mode == "eval":
        inputs["policy"] = ROOT / cfg["diffusion"]["checkpoint"]
    payload = {
        "experiment": "A",
        "variant": variant,
        "seed": seed,
        "mode": mode,
        "config": str(config_path(variant, seed).relative_to(ROOT)),
        "weights": {
            "bc": cfg["diffusion"]["training"]["bc_weight"],
            "anchor": cfg["diffusion"]["training"]["anchor_weight"],
            "q": cfg["diffusion"]["training"]["q_weight"],
            "imagine": cfg["diffusion"]["training"]["imagined_weight"],
        },
        "inputs_sha256": {k: file_sha256(v) for k, v in inputs.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def task(mode: str, index: int, device: str) -> None:
    variant, seed = select_task(index)
    cfg_path = config_path(variant, seed)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"run stage63_a.py make-configs first: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    checkpoint = ROOT / cfg["diffusion"]["checkpoint"]
    out = run_dir(variant, seed)

    if mode == "train":
        if checkpoint.exists() or (out / "diffusion_training.csv").exists():
            raise FileExistsError(f"training output already exists: {checkpoint}")
        write_provenance(cfg, variant, seed, "train")
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/stage5_train_diffusion.py"),
            "--config",
            str(cfg_path),
            "--device",
            device,
            "--fail-if-exists",
        ]
    elif mode == "eval":
        if (out / "evaluation_summary.json").exists() or (out / "evaluation_episodes.csv").exists():
            raise FileExistsError(f"evaluation output already exists in {out}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing trained policy: {checkpoint}")
        write_provenance(cfg, variant, seed, "eval")
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/stage5_evaluate.py"),
            "--config",
            str(cfg_path),
            "--device",
            device,
            "--episodes",
            str(EVAL_EPISODES),
            "--policies",
            ",".join(POLICIES),
        ]
    else:
        raise ValueError(mode)
    print("[stage63a] starting:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"[stage63a] {mode} done: {variant}/s{seed}", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pm = sub.add_parser("make-configs")
    pm.add_argument("--check", action="store_true")
    pt = sub.add_parser("task")
    pt.add_argument("--mode", choices=("train", "eval"), required=True)
    pt.add_argument("--index", type=int, required=True)
    pt.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    if args.command == "make-configs":
        make_configs(["--check"] if args.check else [])
    else:
        task(args.mode, args.index, args.device)


if __name__ == "__main__":
    main()
