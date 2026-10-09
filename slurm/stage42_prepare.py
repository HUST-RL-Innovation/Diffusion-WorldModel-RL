"""Prepare and orchestrate Stage4.2 independent Slurm tasks.

The manifest is written exactly once before sbatch submission. Individual jobs
write only their own configs/checkpoints/logs; the eval job checks all summaries.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.run_stage42 import VARIANTS

DEFAULT_VARIANTS = ("baseline", "q_norm", "critic_delay", "actor_anchor", "combined")
DEFAULT_SEEDS = (42, 43, 44)


def within_root(path: str) -> Path:
    p = Path(path)
    return (p if p.is_absolute() else ROOT / p).resolve()


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_manifest(path: str) -> dict:
    p = within_root(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing manifest: {p}. Run 'init' on the login node first.")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema_version") != 2 or not doc.get("experiments"):
        raise ValueError("Not a valid Stage4.2 manifest")
    return doc


def command_init(args: argparse.Namespace) -> None:
    variants = [s.strip() for s in args.variants.split(",")]
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    if not variants or len(variants) != len(set(variants)) or any(v not in VARIANTS for v in variants):
        raise ValueError(f"Invalid variants: {variants}")
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Training seeds must be non-empty and distinct")
    if min(args.online_steps, args.eval_every, args.eval_episodes) < 1:
        raise ValueError("Steps and evaluation parameters must be positive")
    config_path = within_root(args.config)
    checkpoint = within_root(args.offline_checkpoint)
    if not config_path.is_file():
        raise FileNotFoundError(f"Base config missing: {config_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Offline checkpoint missing: {checkpoint}. Copy it from your PC.")
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not base.get("stage42", {}).get("enabled", False):
        raise ValueError("Base configuration must have stage42.enabled: true")
    for dataset_key in ("offline_train", "offline_val"):
        path = within_root(base["data"][dataset_key])
        if not path.is_file():
            raise FileNotFoundError(f"Missing offline dataset {dataset_key}: {path}. Copy the .npz file from your PC.")

    out = within_root(args.output_root)
    checkpoint_root = within_root(args.checkpoint_root)
    manifest_path = out / "manifest.json"
    parameters = {
        "source": str(checkpoint), "base_config": str(config_path),
        "seeds": seeds, "variants": variants, "online_steps": args.online_steps,
        "eval_every": args.eval_every, "eval_episodes": args.eval_episodes,
        "checkpoint_root": str(checkpoint_root),
    }
    manifest = {
        "schema_version": 2,
        "description": "Stage4.2 Slurm parallel online SAC diagnostics",
        "offline_pretraining_seed_shared": True,
        "offline_checkpoint": str(checkpoint),
        "base_config": str(config_path),
        "parameters": parameters,
        "experiments": [],
    }
    for variant in variants:
        for seed in seeds:
            tag = f"{variant}_s{seed}"
            manifest["experiments"].append({
                "variant": variant, "training_seed": seed, "run_id": tag,
                "config": str(out / "configs" / (tag + ".yaml")),
                "summary": str(out / tag / "model_summary.json"),
                "checkpoint_directory": str(checkpoint_root / tag),
                "status": "pending",
            })
    if manifest_path.exists():
        old = read_manifest(str(manifest_path))
        if old["parameters"] != parameters or [e["run_id"] for e in old["experiments"]] != [e["run_id"] for e in manifest["experiments"]]:
            raise ValueError(f"Conflicting existing manifest: {manifest_path}. Choose new output/checkpoint directories.")
        print(f"[REUSE] Existing manifest: {manifest_path}")
    else:
        write_json_atomic(manifest_path, manifest)
        print(f"[CREATED] {manifest_path}")

    for rec in manifest["experiments"]:
        config = deepcopy(base)
        config["seed"] = rec["training_seed"]
        config["online"].update(VARIANTS[rec["variant"]]["online"])
        config["stage42"].update(VARIANTS[rec["variant"]]["stage42"])
        config["online"].update({
            "environment_steps": args.online_steps,
            "eval_every": args.eval_every,
            "save_eval_checkpoints": True,
        })
        config["evaluation"]["episodes"] = args.eval_episodes
        config["outputs"].update({
            "directory": str(Path(rec["summary"]).parent),
            "checkpoint_directory": rec["checkpoint_directory"],
        })
        destination = Path(rec["config"])
        yaml_text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and destination.read_text(encoding="utf-8") != yaml_text:
            raise ValueError(f"Existing config differs: {destination}. Use a new output-root.")
        destination.write_text(yaml_text, encoding="utf-8")
    print(f"Prepared {len(manifest['experiments'])} jobs. Slurm indices 0..{len(manifest['experiments'])-1}.")
    for i, rec in enumerate(manifest["experiments"]):
        print(f"  task {i:02d}: {rec['run_id']}")


def command_task(args: argparse.Namespace) -> None:
    manifest = read_manifest(args.manifest)
    entries = manifest["experiments"]
    if not (0 <= args.index < len(entries)):
        raise ValueError(f"Task index {args.index} out of range 0..{len(entries)-1}")
    rec = entries[args.index]
    source = manifest["offline_checkpoint"]
    cmd = [sys.executable, str(ROOT / "scripts" / "train_hybrid.py"),
           "--mode", "hybrid", "--config", rec["config"],
           "--offline-checkpoint", source, "--seed", str(rec["training_seed"]),
           "--run-name", "model", "--device", "cpu"]
    print(f"[TASK {args.index}] {rec['run_id']}", flush=True)
    print("Command:", " ".join(cmd), flush=True)
    if args.dry_run:
        return
    summary_file = Path(rec["summary"])
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        if (summary.get("online_training_env_steps") == manifest["parameters"]["online_steps"]
                and str(manifest["parameters"]["online_steps"]) in summary.get("eval_checkpoints", {})):
            print(f"[SKIP COMPLETE] {rec['run_id']}", flush=True)
            return
        raise ValueError(f"Incomplete/conflicting summary exists at {summary_file}; investigate before rerun")
    if not Path(rec["config"]).is_file():
        raise FileNotFoundError(f"Missing pre-generated job config: {rec['config']}")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    subprocess.run(cmd, cwd=ROOT, env=os.environ.copy(), check=True)
    if not summary_file.is_file():
        raise RuntimeError(f"Training process exited successfully but no summary: {summary_file}")


def command_check(args: argparse.Namespace) -> None:
    doc = read_manifest(args.manifest)
    count = 0
    incomplete = []
    for rec in doc["experiments"]:
        summary_path = Path(rec["summary"])
        if not summary_path.is_file():
            incomplete.append(rec["run_id"] + " (missing summary)")
            rec["status"] = "missing"
            continue
        try:
            summ = json.loads(summary_path.read_text(encoding="utf-8"))
            if int(summ.get("online_training_env_steps", -1)) != int(doc["parameters"]["online_steps"]):
                raise ValueError("wrong online step count")
            checkpoints = summ.get("eval_checkpoints", {})
            for step in (0, doc["parameters"]["online_steps"]):
                ckpt = checkpoints.get(str(step))
                if not ckpt or not Path(ckpt).is_file():
                    raise ValueError(f"missing checkpoint step={step}")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as ex:
            incomplete.append(rec["run_id"] + f" ({ex})")
            rec["status"] = "incomplete"
            continue
        count += 1
        rec["status"] = "complete"
    print(f"Completed: {count}/{len(doc['experiments'])}")
    if incomplete:
        print("Incomplete jobs:\n  " + "\n  ".join(incomplete), file=sys.stderr)
        raise SystemExit(2)
    write_json_atomic(within_root(args.manifest), doc)
    print("All jobs passed checkpoint/summary checks; manifest statuses updated.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    init = sub.add_parser("init")
    init.add_argument("--config", default="configs/stage42_pendulum.yaml")
    init.add_argument("--offline-checkpoint", default="checkpoints/hybrid/offline_stable_offline.pt")
    init.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    init.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    init.add_argument("--online-steps", type=int, default=10000)
    init.add_argument("--eval-every", type=int, default=2000)
    init.add_argument("--eval-episodes", type=int, default=10)
    init.add_argument("--output-root", default="runs/stage42_slurm")
    init.add_argument("--checkpoint-root", default="checkpoints/stage42_slurm")
    task = sub.add_parser("task")
    task.add_argument("--manifest", default="runs/stage42_slurm/manifest.json")
    task.add_argument("--index", type=int, required=True)
    task.add_argument("--dry-run", action="store_true")
    check = sub.add_parser("check")
    check.add_argument("--manifest", default="runs/stage42_slurm/manifest.json")
    args = parser.parse_args()
    {"init": command_init, "task": command_task, "check": command_check}[args.mode](args)


if __name__ == "__main__":
    main()
