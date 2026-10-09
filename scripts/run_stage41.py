"""Stage4.1 controlled ablations on one trusted selected offline checkpoint.

Example:
  python scripts/run_stage41.py --families ratio,bc,lr --seeds 42,43,44
  python scripts/run_stage41.py --families bc --seeds 42 --online-steps 1000

By default, the selected OFFLINE checkpoint is reused for ALL variants and
online RNG seeds. The resulting seed uncertainty captures ONLINE fine-tuning
variability, not variability of independently trained offline representations.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]

VARIANTS = {
    "baseline": {"family": "baseline", "changes": {}},
    "ratio_025": {"family": "ratio", "changes": {
        "offline_fraction_start": 0.25, "offline_fraction_end": 0.25,
        "offline_fraction_schedule": "constant"}},
    "ratio_050": {"family": "ratio", "changes": {
        "offline_fraction_start": 0.50, "offline_fraction_end": 0.50,
        "offline_fraction_schedule": "constant"}},
    "ratio_075": {"family": "ratio", "changes": {
        "offline_fraction_start": 0.75, "offline_fraction_end": 0.75,
        "offline_fraction_schedule": "constant"}},
    "bc_fixed": {"family": "bc", "changes": {"bc_schedule": "constant"}},
    "bc_off": {"family": "bc", "changes": {"bc_schedule": "off"}},
    "lr_half": {"family": "lr", "changes": {"lr_scale": 0.5}},
    "lr_fifth": {"family": "lr", "changes": {"lr_scale": 0.2}},
}


def choose_variants(families: list[str]) -> list[str]:
    invalid = set(families) - {"ratio", "bc", "lr"}
    if invalid:
        raise ValueError(f"Unknown ablation families: {sorted(invalid)}")
    return ["baseline"] + [name for name, spec in VARIANTS.items()
                           if name != "baseline" and spec["family"] in families]


def write_manifest(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/stage41_pendulum.yaml")
    p.add_argument("--offline-checkpoint", default="checkpoints/hybrid/offline_stable_offline.pt")
    p.add_argument("--families", default="ratio,bc,lr", help="Comma-separated: ratio,bc,lr")
    p.add_argument("--seeds", default="42,43,44", help="Online training seeds, comma-separated")
    p.add_argument("--online-steps", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--output-root", default="runs/stage41")
    p.add_argument("--checkpoint-root", default="checkpoints/stage41")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="Rerun and overwrite existing experiment files")
    args = p.parse_args()
    families = [part.strip() for part in args.families.split(",") if part.strip()]
    variants = choose_variants(families)
    seeds = [int(x.strip()) for x in args.seeds.split(",")]
    if not seeds or len(set(seeds)) != len(seeds):
        p.error("--seeds needs distinct integer values")
    if args.online_steps is not None and args.online_steps < 1:
        p.error("--online-steps must be positive")
    if args.eval_every < 1 or args.eval_episodes < 1:
        p.error("Evaluation cadence and episodes must be positive")
    cfg_path = (ROOT / args.config).resolve()
    base = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    source_ckpt = (ROOT / args.offline_checkpoint).resolve()
    if not args.dry_run and not source_ckpt.is_file():
        p.error(f"Missing selected offline checkpoint: {source_ckpt}\n"
                "First train --mode offline --run-name offline_stable")
    output_root = (ROOT / args.output_root).resolve()
    ckpt_root = (ROOT / args.checkpoint_root).resolve()
    manifest_path = output_root / "manifest.json"
    if manifest_path.exists() and not args.force:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (old.get("offline_checkpoint") != str(source_ckpt) or
                old.get("seeds") != seeds or old.get("variants") != variants or
                old.get("base_config") != str(cfg_path) or
                old.get("checkpoint_root") != str(ckpt_root) or
                old.get("eval_every") != args.eval_every or
                old.get("eval_episodes_during_training") != args.eval_episodes or
                old.get("online_steps") != (args.online_steps or int(base["online"]["environment_steps"]))):
            p.error(f"Manifest exists with different settings: {manifest_path}. "
                    "Use a NEW --output-root/--checkpoint-root; do not mix experiments.")
        manifest = old
    else:
        manifest = {
            "schema_version": 1,
            "description": "Online fine-tuning ablations sharing one offline-pretrained checkpoint",
            "offline_checkpoint": str(source_ckpt),
            "offline_pretraining_seed_shared": True,
            "base_config": str(cfg_path),
            "checkpoint_root": str(ckpt_root),
            "seeds": seeds,
            "variants": variants,
            "online_steps": args.online_steps or int(base["online"]["environment_steps"]),
            "eval_every": args.eval_every,
            "eval_episodes_during_training": args.eval_episodes,
            "eval_seed": int(base["evaluation"]["seed"]),
            "experiments": [],
        }
        for name in variants:
            for seed in seeds:
                run_id = f"{name}_s{seed}"
                manifest["experiments"].append({
                    "variant": name, "family": VARIANTS[name]["family"],
                    "training_seed": seed, "run_id": run_id,
                    "config": str(output_root / "configs" / f"{run_id}.yaml"),
                    "summary": str(output_root / run_id / "model_summary.json"),
                    "checkpoint_directory": str(ckpt_root / run_id),
                    "status": "pending",
                })
    for record in manifest["experiments"]:
        variant = record["variant"]
        seed = record["training_seed"]
        cfg = deepcopy(base)
        cfg["seed"] = seed
        cfg["online"].update(VARIANTS[variant]["changes"])
        cfg["online"].update({
            "eval_every": args.eval_every,
            "save_eval_checkpoints": True,
        })
        cfg["evaluation"]["episodes"] = args.eval_episodes
        cfg["outputs"]["directory"] = str(Path(record["summary"]).parent)
        cfg["outputs"]["checkpoint_directory"] = record["checkpoint_directory"]
        if args.online_steps is not None:
            cfg["online"]["environment_steps"] = args.online_steps
        # Ensure the baseline exactly matches the Stage4 online settings.
        cfg["online"].setdefault("normalized_actor_q", False)
        cfg["online"].setdefault("lr_scale", 1.0)
        path = Path(record["config"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        command = [sys.executable, str(ROOT / "scripts/train_hybrid.py"),
                   "--mode", "hybrid", "--config", str(path),
                   "--offline-checkpoint", str(source_ckpt),
                   "--seed", str(seed), "--run-name", "model", "--device", args.device]
        summary_path = Path(record["summary"])
        if summary_path.exists() and not args.force:
            print(f"[SKIP existing] {record['run_id']}", flush=True)
            record["status"] = "complete"
            continue
        print("[DRY RUN] " if args.dry_run else "[RUN] ", record["run_id"], flush=True)
        if not args.dry_run:
            try:
                subprocess.run(command, cwd=ROOT, check=True)
                record["status"] = "complete"
            except subprocess.CalledProcessError:
                record["status"] = "failed"
                write_manifest(manifest_path, manifest)
                raise
        else:
            print(" ".join(command), flush=True)
        write_manifest(manifest_path, manifest)
    write_manifest(manifest_path, manifest)
    print(f"Manifest: {manifest_path}")
    print("Evaluate with: python scripts/evaluate_stage41.py --manifest "
          f"{manifest_path} --episodes 50")


if __name__ == "__main__":
    main()
