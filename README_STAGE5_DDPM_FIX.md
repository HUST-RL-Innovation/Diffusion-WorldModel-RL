# Stage5 DDPM alignment patch

## What changes

The original Stage5 objective used `differentiable_ddim()` with a `tanh` projection of the predicted clean action at *every* reverse step, whereas Stage3's execution policy uses stochastic DDPM with a final action clamp. The 10-episode Pendulum sampler comparison indicated a large mismatch between these two samplers. This patch:

1. Adds **`differentiable_ddpm()`**, an ancestral DDPM sampler implemented without `no_grad`, with identical forward random draws and equations to the pre-existing Stage3 `GaussianDiffusionPolicy.sample()`.
2. Uses it in `diffusion_rl_loss()` to optimize the action distribution that is actually evaluated in `diffusion_rl_ddpm`.
3. Uses **DDPM candidate generation** for `wm_diffusion_bc` / `wm_diffusion_rl` planning, instead of the mismatched tanh-DDIM candidate generation.
4. Preserves the earlier `stage5_evaluate.py` **lambda late-binding fix**.
5. Keeps `differentiable_ddim()` and the `*_ddim` evaluation modes for ablation/diagnostics. No change to Stage3, Stage4, Stage4.2 code.

**Scientific cautions:** This fixes training/evaluation distribution alignment, not empirical policy quality. It does not guarantee improvement over SAC or BC. At terminal action clamping, gradients may vanish when sampled actions saturate; monitor the action saturation fraction. The frozen Q/world model may be inaccurate out-of-distribution. The existing quickcheck RL checkpoint was trained with DDIM and **must be re-trained** with this patch before its DDPM-alignment performance can be evaluated.

## Install (Windows PowerShell, from repo root)

```powershell
# Preserve a backup first
Copy-Item models/stage5/policy.py models/stage5/policy.py.before_ddpm.bak
Copy-Item models/stage5/__init__.py models/stage5/__init__.py.before_ddpm.bak
Copy-Item scripts/stage5_evaluate.py scripts/stage5_evaluate.py.before_ddpm.bak

Expand-Archive -LiteralPath Stage5_DDPM_Alignment_Fix.zip -DestinationPath . -Force
python -m pytest -q tests/test_stage5.py tests/test_stage5_ddpm_alignment.py tests/test_stage5_evaluation_bindings.py
```

## Reuse trained short-check world model and train an independent DDPM-aligned RL checkpoint

```powershell
@'
import yaml
from pathlib import Path
c = yaml.safe_load(Path('configs/stage5_quickcheck.yaml').read_text(encoding='utf-8'))
c['diffusion']['checkpoint'] = 'checkpoints/stage5_ddpm_check/diffusion_rl.pt'
c['output_dir'] = 'runs/stage5_ddpm_check'
Path('configs/stage5_ddpm_check.yaml').write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8')
'@ | python -

python -u scripts/stage5_train_diffusion.py --config configs/stage5_ddpm_check.yaml --device cpu --steps 100
python -u scripts/stage5_evaluate.py --config configs/stage5_ddpm_check.yaml --device cpu --episodes 10 --policies sac,diffusion_bc_ddpm,diffusion_rl_ddpm,wm_sac,wm_diffusion_bc,wm_diffusion_rl
```

Note: a 30-update world model and 100-update diffusion RL actor are still only for **interface/numerical validation**, not full research conclusions. Original trial outputs are untouched. Train the full Stage5 configuration only if the diagnostics and short-check results are sensible.
