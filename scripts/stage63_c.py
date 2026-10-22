"""Stage6.3-C: re-run the Stage6.1 conservative_full ablation with a
non-degenerate online update budget.

Stage6.1's "conservative_full" used SAC actor LR 1e-5, BC=0.5, reference=1.0,
which changed the deterministic SAC return by only -0.44.  This experiment
keeps the same frozen-teacher / frozen-collection design but uses a normal
offline-to-online LR and much weaker anchors, so that the online data can
actually change the policy.  It is the positive-control counterpart to the
near-no-op Stage6.1 run.

Outputs are isolated under checkpoints/stage63/c_qnorm and runs/stage63/c_qnorm.
Evaluation uses a new reset-seed band 110000..110099.
"""
from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)
EVAL_SEED = 110000
EVAL_EPISODES = 100


def config_path(seed: int) -> Path:
    return ROOT / "configs" / f"stage63_c_qnorm_s{seed}.yaml"


def run_dir(seed: int) -> Path:
    return ROOT / f"runs/stage63/c_qnorm/s{seed}"


def build_config(seed: int) -> dict:
    source = ROOT / "configs" / f"stage61_conservative_full_s{seed}.yaml"
    if not source.is_file():
        raise FileNotFoundError(f"missing Stage6.1 source config: {source}")
    cfg = copy.deepcopy(yaml.safe_load(source.read_text(encoding="utf-8")))
    if int(cfg["seed"]) != seed:
        raise ValueError(f"seed mismatch in {source}")

    cfg["output_dir"] = str(run_dir(seed).relative_to(ROOT))
    cfg["evaluation"] = {
        "seed": EVAL_SEED,
        "episodes": EVAL_EPISODES,
        "heldout_note": "Stage6.3-C new final holdout; never used for tuning",
    }
    c = cfg["stage61"]
    c["variant"] = "conservative_full"
    c.update(
        offline_updates=200,
        online_steps=2000,
        collection_policy="frozen_diffusion",
        batch_size=128,
        offline_fraction=0.85,
        offline_fraction_world=0.75,
        sac_updates_per_step=1,
        sac_update_interval=4,
        diffusion_updates_per_step=1,
        diffusion_update_interval=2,
        world_update_interval=100,
        world_updates_per_interval=5,
        # The actual intervention: normal LR, weak anchors, q_norm still on.
        policy_lr=3e-5,
        world_lr=3e-5,
        sac_actor_lr=1e-4,
        sac_critic_lr=2e-4,
        sac_alpha_lr=1e-4,
        sac_bc_weight=0.1,
        sac_cql_weight=0.05,
        sac_reference_weight=0.1,
        sac_actor_q_weight=0.5,
        sac_normalized_q=True,
        sac_freeze_actor=False,
        diff_reference_weight=0.1,
        eval_every=500,
        dev_seed=105000,
        dev_episodes=24,
        outputs={
            "sac": f"checkpoints/stage63/c_qnorm/s{seed}/sac.pt",
            "world_model": f"checkpoints/stage63/c_qnorm/s{seed}/world_model.pt",
            "diffusion": f"checkpoints/stage63/c_qnorm/s{seed}/diffusion.pt",
            "warm_diffusion": f"checkpoints/stage63/c_qnorm/s{seed}/warm_diffusion.pt",
        },
    )
    cfg["stage63"] = {
        "experiment": "C_qnorm_normal_lr",
        "training_seed": seed,
        "eval_seed": EVAL_SEED,
        "eval_episodes": EVAL_EPISODES,
        "purpose": "positive control for whether online data can change the policy under a stable q_norm update",
    }
    return cfg


def make_configs(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    for seed in SEEDS:
        path = config_path(seed)
        cfg = build_config(seed)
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


def task(mode: str, seed: int, device: str) -> None:
    if seed not in SEEDS:
        raise ValueError(seed)
    cfg_path = config_path(seed)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"run stage63_c.py make-configs first: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out = run_dir(seed)
    if mode == "train":
        if out.exists() or (ROOT / cfg["stage61"]["outputs"]["sac"]).exists():
            raise FileExistsError(f"training output already exists: {out}")
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/stage61_train.py"),
            "--config",
            str(cfg_path),
            "--device",
            device,
        ]
    elif mode == "eval":
        if (out / "evaluation" / "evaluation_summary.json").exists():
            raise FileExistsError(f"evaluation output already exists: {out / 'evaluation'}")
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/stage61_eval.py"),
            "--config",
            str(cfg_path),
            "--device",
            device,
            "--episodes",
            str(EVAL_EPISODES),
        ]
    else:
        raise ValueError(mode)
    print("[stage63c] starting:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"[stage63c] {mode} done: s{seed}", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pm = sub.add_parser("make-configs")
    pm.add_argument("--check", action="store_true")
    pt = sub.add_parser("task")
    pt.add_argument("--mode", choices=("train", "eval"), required=True)
    pt.add_argument("--seed", type=int, required=True)
    pt.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    if args.command == "make-configs":
        make_configs(["--check"] if args.check else [])
    else:
        task(args.mode, args.seed, args.device)


if __name__ == "__main__":
    main()
