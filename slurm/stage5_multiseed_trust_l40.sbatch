#!/bin/bash
#SBATCH --job-name=stage5_multiseed
#SBATCH --partition=hepnodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --array=43-45%1
#SBATCH --time=24:00:00
#SBATCH --output=stage5_multi_%A_%a.out
#SBATCH --error=stage5_multi_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"

PYTHON=/home/hlx/.local/miniconda/envs/rl_stage42/bin/python
export STAGE5_SEED="${SLURM_ARRAY_TASK_ID}"

"$PYTHON" - <<'PY'
import os
from pathlib import Path
import yaml

seed = int(os.environ["STAGE5_SEED"])

cfg = yaml.safe_load(
    Path("configs/stage5_trust_k4_r100.yaml").read_text(encoding="utf-8")
)

assert cfg["planner"]["candidates"] == 4
assert cfg["planner"]["horizon"] == 2
assert cfg["planner"]["score_mode"] == "world_full"
assert float(cfg["planner"]["trust_radius"]) == 1.0

cfg["seed"] = seed
cfg["world_model"]["checkpoint"] = (
    f"checkpoints/stage5/replicas/{seed}/world_ensemble.pt"
)
cfg["diffusion"]["checkpoint"] = (
    f"checkpoints/stage5/replicas/{seed}/diffusion_rl.pt"
)
cfg["output_dir"] = f"runs/stage5/replicas/{seed}"
cfg["evaluation"]["seed"] = 50000
cfg["evaluation"]["episodes"] = 100
cfg["evaluation"]["policies"] = [
    "sac",
    "diffusion_bc_ddpm",
    "diffusion_rl_ddpm",
    "wm_diffusion_rl",
]

path = Path(f"configs/stage5_replica_s{seed}.yaml")
path.write_text(
    yaml.safe_dump(cfg, sort_keys=False),
    encoding="utf-8"
)
print(f"[config] seed={seed} file={path}", flush=True)
PY

"$PYTHON" -u scripts/stage5_run.py \
    --config "configs/stage5_replica_s${STAGE5_SEED}.yaml" \
    --device cuda \
    --world-steps 6000 \
    --diffusion-steps 4000 \
    --eval-episodes 100
