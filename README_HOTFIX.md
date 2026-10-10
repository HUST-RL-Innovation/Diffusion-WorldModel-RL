# Stage5 hotfix: world-model evaluation lambdas

`stage5_evaluate.py` mistakenly used `lambda o: obj.act(o, device)` for all three planners and then reassigned `obj`. Python binds the name at invocation, so all three agents used the final `wm_diffusion_rl` planner.

This hotfix captures the correct planner at definition time with `lambda o, planner=obj: planner.act(o, device)` for all three strategies. It does **not** change trained weights, critic, diffusion sampler, or planning scoring.

## PowerShell installation (from repository root)

```powershell
Copy-Item scripts/stage5_evaluate.py scripts/stage5_evaluate_before_hotfix.py.bak
Expand-Archive -LiteralPath Stage5_Evaluation_Hotfix.zip -DestinationPath . -Force
python -m pytest -q tests/test_stage5_evaluation_bindings.py tests/test_stage5.py
python scripts/stage5_evaluate.py --config configs/stage5_quickcheck.yaml --device cpu --episodes 2 --policies wm_sac,wm_diffusion_bc,wm_diffusion_rl
python scripts/stage5_plot.py --config configs/stage5_quickcheck.yaml
```

CAUTION: the selective re-evaluation replaces `evaluation_summary.json` and `evaluation_episodes.csv` in the quickcheck output with only three planner policies, not the previous eight-policy comparison. Use a copied configuration with a different `output_dir` if you need to preserve the previous evaluation. This patch fixes only the late-bound planner issue. Large DDIM/DDPM behavior discrepancies still require investigation before long training.
