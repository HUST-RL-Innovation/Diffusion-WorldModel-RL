# Stage 12.0 X01 — first-decision × later-search crossover

Main report: [STAGE120_X01_RESULTS.md](../../../STAGE120_X01_RESULTS.md)

Hopper 52–59; 64 starts; FF/LL reused from Stage 11.9; FL/LF newly collected
(1,024 episodes). QA: 8 FF/LL replays exact; 1,024 episodes verified; new
FL/LF first decisions match FF/LL. Weighted by old LF32 choices: first -5.83,
later +202.23, interaction +13.50, total +196.40; later effect dominates.

Files: `x01_all.csv`, `x01_models.csv`, `x01_effects.json`,
`x01_bootstrap.csv`, `x01_bootstrap.json`, `x01_qa.json`,
`stage120_x01_results.tar.gz`. Raw run:
`~/workspace/Diffusion-WorldModel-RL/runs/stage120_x01_20261216`.
