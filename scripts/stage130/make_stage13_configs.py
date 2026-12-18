"""Generate Stage 13.0 convergence configs for 12 seeds x 2 tasks.

Full profile: IQL 200k, FQE 100k (Twin-Q), WM 30k, DDPM 50k.
Smoke profile: 100 steps for each role, separate output roots.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

TASKS = {
    "walker": {"data_dir": "data/stage104/walker2d", "env": "Walker2d-v5", "dim": 6},
    "hopper": {"data_dir": "runs/stage115_local_rank_20261212/hopper", "env": "Hopper-v5", "dim": 3},
}
SEEDS = list(range(84, 96))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--profile", choices=("full", "smoke"), default="full")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--tag", default="", help="suffix for output roots, e.g. _12k")
    p.add_argument("--iql-steps", type=int, default=None)
    args = p.parse_args(argv)
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    root = args.output_root
    smoke = args.profile == "smoke"
    iql_steps = args.iql_steps if args.iql_steps is not None else (100 if smoke else 200000)
    wm_steps = 100 if smoke else 30000
    diff_steps = 100 if smoke else 50000
    iql_base = yaml.safe_load(Path("configs/stage107_iql_walker_s43.yaml").read_text())
    wm_base = yaml.safe_load(Path("configs/stage104_world_walker_s43.yaml").read_text())
    diff_base = yaml.safe_load(Path("configs/stage104_diffusion_bc_walker_s43.yaml").read_text())
    ckpt_root = root / ("checkpoints/stage130_smoke" if smoke else f"checkpoints/stage130{args.tag}")
    run_root = root / ("runs/stage130_smoke" if smoke else f"runs/stage130{args.tag}")
    for task, meta in TASKS.items():
        for seed in args.seeds:
            dim = meta["dim"]
            # IQL config
            iql = yaml.safe_load(yaml.safe_dump(iql_base))
            iql.update(seed=seed,
                       data={"train": f"{meta['data_dir']}/train.npz", "val": f"{meta['data_dir']}/val.npz"},
                       action_low=[-1.0] * dim, action_high=[1.0] * dim,
                       output=str(ckpt_root / f"iql_{task}_s{seed}.pt"),
                       output_dir=str(run_root / f"iql_{task}_s{seed}"))
            iql["training"].update(steps=iql_steps, batch_size=256, hidden=256)
            (out / f"iql_{task}_s{seed}.yaml").write_text(yaml.safe_dump(iql, sort_keys=False))
            # World model configs (with and without termination head)
            for kind, predict in (("world_done", True), ("world_nodone", False)):
                wm = yaml.safe_load(yaml.safe_dump(wm_base))
                wm.update(seed=seed,
                          data={"train": f"{meta['data_dir']}/train.npz", "val": f"{meta['data_dir']}/val.npz"},
                          torch_threads=4)
                wm["world_model"].update(
                    checkpoint=str(ckpt_root / f"{kind}_{task}_s{seed}.pt"),
                    members=5, hidden_dim=256, pendulum_projection=False,
                    predict_done=predict, done_pos_weight=10.0,
                    steps=wm_steps, batch_size=256,
                    eval_every=50 if smoke else 1000, lr=0.0003,
                    obs_mse_scale=1.0, reward_mse_scale=1.0)
                wm["output_dir"] = str(run_root / f"{kind}_{task}_s{seed}")
                (out / f"{kind}_{task}_s{seed}.yaml").write_text(yaml.safe_dump(wm, sort_keys=False))
            # Diffusion policy config
            diff = yaml.safe_load(yaml.safe_dump(diff_base))
            diff.update(seed=seed,
                        env={"id": meta["env"], "horizon": 1000},
                        data={"dataset_dir": meta["data_dir"]})
            diff["policy"].update(condition_type="obs", num_diffusion_steps=16)
            diff["training"].update(steps=diff_steps, batch_size=256, learning_rate=0.0003,
                                    log_every=50 if smoke else 1000, eval_every=50 if smoke else 2000,
                                    eval_batch_size=2048,
                                    checkpoint_dir=str(ckpt_root),
                                    checkpoint_name=f"diff_{task}_s{seed}.pt")
            diff["world_model"]["checkpoint"] = ""
            (out / f"diff_{task}_s{seed}.yaml").write_text(yaml.safe_dump(diff, sort_keys=False))
    print(f"wrote configs for {len(args.seeds)} seeds x {len(TASKS)} tasks to {out}")


if __name__ == "__main__":
    main()
