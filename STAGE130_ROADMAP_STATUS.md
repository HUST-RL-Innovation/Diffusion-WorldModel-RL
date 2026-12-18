# Stage 13.0 roadmap status

2026-12-17 · branch `stage13.0-gate1` · hep0 L40 (6 GPUs)

## Phase 0 — completed

| Task | Status | Evidence |
|---|---|---|
| P0-1 shard survival/termination diagnostics | **done** | `STAGE130_P0_RESULTS.md`, `docs/results/stage130_p0_shards/` |
| P0-2 equal-exposure front-8/back-8 (3,072 episodes) | **done** | `STAGE130_P0_RESULTS.md`, `docs/results/stage130_p0b_frontback/` |
| P0-3 GPU training pipeline + Minari exporter | **done** | L40 smoke for IQL/Twin-FQE/WM-done/WM-nodone/DDPM; `scripts/stage130/`; `prepare_minari_dataset.py`; eval remains CPU `run_arm` for now |

P0-2 key result: weighted front +15.24 [−10.63, 42.44], back **+197.99 [110.74, 266.62]**, interaction −11.07 [−64.27, 38.70]; planned and actual calls 16 per mixed arm (8 front / 8 back). This removes the 1-vs-15 exposure confound from X01/X02-A.

Note: P0-1's F−L numbers are descriptive model-average F−L contrasts, not the
Stage 12.0 matching contrast (LF32−Shuffle). They answer a different question.

## Phase 1 — in progress (Gate 1)

### P1-1 converged training

12 new seeds per task, **84–95**; seeds not used in Stage 11.8–12.0. All raw/code output is outside the Git branch under
`~/workspace/Diffusion-WorldModel-RL/runs/stage130/` and `checkpoints/stage130/` on hep0.

| Role | Steps | Config | Array | Device |
|---|---:|---|---|---|
| IQL actor | 200,000 | `configs/iql_*_s{84..95}.yaml` | `15299` (running) | GPU |
| Twin-Q FQE | 100,000 | `fqe_*` (2 independent critics) | `15452` | CPU (24 concurrent, waits for actors) |
| WM with done head | 30,000 | `world_done_*` | `15449` | CPU |
| WM no-done ablation | 30,000 | `world_nodone_*` | `15450` | CPU |
| DDPM proposal | 50,000 | `diff_*` | `15451` | CPU |

Mapping for array index 0–23: `task = walker if idx < 12 else hopper`; `seed = 84 + idx % 12`.
Every job requests `--gres=gpu:L40:1`, 4 CPUs, 32 GB; logs in `runs/stage130/logs/`.

CPU FQE/WM/DDPM were started after benchmarking single-thread CPU throughput
(FQE 2k steps 20s; WM 1k steps 21s; DDPM 1k steps 55s) and cancelling the
GPU-queued versions. This overlaps them with GPU IQL and avoids waiting for the
GPU queue serially; smoke tests verified the same code paths on GPU.

Evaluation arrays (queued with dependencies on the CPU roles):

| Evaluation | Array |
|---|---|
| standard test, done WM | `15585` |
| standard calibration, done WM | `15586` |
| standard test, no-done WM | `15587` |
| dense5 test, done WM | `15588` |
| dense1 test, 6 seeds (pilot) | submit after dense5 |

### P1-2 termination-head ablation

WM done vs no-done are trained for the same 12 seeds ×2 tasks at 30k steps. Evaluation will compare B/L/F and model-level F−L heterogeneity under the done and no-done WMs. P0-1 predicts this matters most for Hopper; a null result would weaken the termination-hazard explanation.

### P1-3 dense search protocol

Pending. `scripts/stage120/roles.py` currently fixes `STRIDE=5`, `INTERVENTIONS=16`. The Stage 13 evaluation will compare:
- original: stride 5, 16 interventions;
- dense5: stride 5, no 16 cap (up to 200);
- dense1: every step.

All 64 shared starts and the same B/L/F arms; report actual calls, early termination, and LF32−Shuffle.

## Gate 1

**Gate 1 FAIL (pre-registered rubric).** See [STAGE130_P1_RESULTS.md](STAGE130_P1_RESULTS.md).

- H1 fails: Hopper 0/12 F-wins; Walker 4/12.
- H2 fails: Hopper LF32−Shuffle 0.00; Walker +45.69 [0.00, 96.35].
- H3/H4: done head improves F but does not restore heterogeneity; dense5/dense1 make F worse.
- Converged IQL (200k) makes B the best arm on both tasks; Stage 12.0 F-benefit heterogeneity is not replicated.

**Next branch: Phase 2B/3B (diagnostic/repair).**

Phase 2B root cause is complete ([STAGE130_P2B_RESULTS.md](STAGE130_P2B_RESULTS.md)):

- **12k IQL** with the same Twin-Q/done WM/DDPM restores heterogeneity and matching:
  Hopper 6/12 F-wins, LF32−Shuffle +128.59 [45.09, 192.91]; Walker 3/12, +157.18
  [0.00, 287.20].
- **Single-Q FQE at 200k** still fails H1: Hopper 1/12, Walker 2/12; Twin-Q is not the
  primary cause.
- Done head and dense search are secondary magnitude effects, not the root cause.
- The Stage 12.0 phenomenon is primarily an **under-training artifact**; the next move
  is an intermediate-step dose curve and a diagnostic/repair paper line, not a
  converged model-dependent-range claim.

Stage 12.0 frozen C1/C2 numbers are unchanged and are not recomputed from Stage 13 training.

## Next commands

```bash
# monitor
squeue -u "$USER" -o "%i %j %T %M %R"
ls ~/workspace/Diffusion-WorldModel-RL/checkpoints/stage130 | sort
# logs
tail -n 20 ~/workspace/Diffusion-WorldModel-RL/runs/stage130/logs/iql_*.out
```
