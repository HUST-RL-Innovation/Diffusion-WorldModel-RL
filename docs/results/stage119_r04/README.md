# Stage 11.9 R04/P2 — independent W′/Q′ offline rescoring

Main report: [STAGE119_R04_RESULTS.md](../../../STAGE119_R04_RESULTS.md)

Result: the Hopper old-group gate fails. All 8 Hopper models choose F; no model
chooses L; matched minus frequency-preserving shuffle is 0 on both old deployment
grids. Walker also chooses F 8/8. The method is not validated; no 60–83 new-seed
validation and no R05–R08 training were started.

Files: `offline_predictions.csv`, `offline_pools.csv`, `offline_states.csv`,
`offline_manifest.json`, `gate/gate.csv`, `gate/gate.json`, `freeze.sha256`,
and `stage119_r04_results.tar.gz` (code, configs, fit metadata, summary, 32
extra checkpoints, protocol). Raw run:
`~/workspace/Diffusion-WorldModel-RL/runs/stage119_r04_prime_20261216`.
