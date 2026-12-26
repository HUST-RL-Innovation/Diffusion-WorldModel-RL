# Stage 13.0 Phase 3B-2 TD3+BC protocol (dev seeds 84–89)

2026-12-27, written before TD3+BC evaluation results.

## Purpose

Check that RATSB2's safety and the convergence reversal are not specific to IQL:
train a second offline algorithm, TD3+BC (deterministic actor + explicit BC penalty),
on Hopper/Walker medium data, then evaluate RATSB2.

## Models / data

- Existing medium data: `data/stage104/walker2d` (Walker2d-v5) and
  `runs/stage115_local_rank_20261212/hopper` (Hopper-v5), seeds 84–89.
- TD3+BC 200k steps, seeds 84–89 ×2 tasks (12 actors), stage73 architecture (hidden
  256, γ=0.99, τ=0.005, lr=3e-4, policy_noise=0.2, noise_clip=0.5, bc_coef=1.0);
  12 concurrent CPU jobs.
- 5-member FQE 100k ensembles on the TD3+BC actors; reuse the dev medium done-WM 30k
  and DDPM 50k (data-only, same seeds) for consistency with the IQL comparison.
- Candidate frozen: RATSB2 β=0.6, cooldown 5, TR+DDPM pool, WM filter, DDPM budget 2.
  No task/algorithm-specific tuning.

## Evaluation / predictions

- Seeds 84–89, 64 starts; standard/dense5/dense1; B = direct TD3+BC; paired bootstrap
  20,000; 6 models/task.
- Predictions: (1) dense1 does not collapse; (2) standard/dense5 non-inferior;
  (3) any positive gain is exploratory (medium already near-optimal).
- TD3+BC convergence reversal at 12k is not part of this run (200k only); if time
  allows, a 12k TD3+BC check would be added separately.

No post-hoc task-specific change of β/budget.
