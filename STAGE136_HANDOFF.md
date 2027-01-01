# Stage 13.6 handoff — archived operations

**2027-01-01 update.** Phase 3B completed. See the [results](STAGE136_ANTMAZE_HOLDOUT_RESULTS.md).
The pending-state notes below are historical. Do not relaunch these jobs.

2026-12-31 22:25 CST · branch `stage13.6-ccfa` (commit `4a8949a`) · Phase
1A/1B, Phase 2 Holdout, and Phase 3A pilot are complete; **3B
is launched but unfinished**.  All 3B gates and hashes are in
`STAGE136_ANTMAZE_PROTOCOL.md` and its addendum.

## 1. Current cluster jobs (22:25)

- `8766` — `stage136_antmaze_iql_seeds.sbatch`, array `0-15%4`, `N_SEEDS=8`,
  `SEED_START=135`; seeds s135–s142, both tasks.  At 22:21: jobs 0–3 running
  (umaze s135–s138, 100k–163k/1M), 12 pending.  Expected total completion
  around 06:00–07:00 CST (4 waves × ~2.3 h) depending on shared GPUs.
- `8867` — `stage136_antmaze_base_eval.sbatch`, dependency `afterok:8766`;
  runs 64 resets/seed for all 16 models and writes
  `runs/stage136_antmaze/base_eval/eval_{task}_s{seed}.json`.  No 3B base
  result exists yet.
- `9079` — `stage136_3b_orchestrator.sbatch` on `hepnode0` (CPU-only
  gatekeeper; submitted 22:24).  It waits for 8766 and 8867, runs the base
  admission gate, then **only on PASS** submits DDPM/FQE, checks the 32-model
  calibration gate, runs B/R16-only DDPM sanity, then submits the full
  short/dense probes and the locked 18-test Holm summary.  It stops on the
  first failed gate.  Status: `runs/stage136_antmaze/3b_pipeline_status.json`;
  log: `runs/stage130/logs/s136_3b_orch_9079.{out,err}`.  If the gatekeeper
  is still pending/running, check the status file before submitting anything
  manually (avoid duplicate jobs).
- No 3B DDPM/FQE/probe has been launched (protocol requires base admission
  first).  `hepnode2` excluded everywhere.
- Monitor:
  ```bash
  squeue -u "$USER" -o "%i %j %t %M %L %N"
  squeue -j 8766,8867 -o "%i %t %R"
  ```

## 2. After IQL completes — strict gate order

All commands run from `~/workspace/Diffusion-WorldModel-RL-stage135` with
`root="$HOME/workspace/Diffusion-WorldModel-RL"` and
`PY="$HOME/.local/miniconda/envs/rl_stage42/bin/python"`.

1. Confirm 16 new IQL checkpoints exist under
   `checkpoints/stage136_antmaze/iql/iql_antmaze_{umaze,medium_diverse}_s{135..142}.pt`.
2. Confirm job 8867 finished and 16 base-eval JSONs exist; run base admission:
   ```bash
   "$PY" -B scripts/stage130/stage136_antmaze_base_gate.py --root "$root" \
     --out "$root/runs/stage136_antmaze/base_gate_3b.json"
   ```
   Gate: mean success over 8 seeds ≥75% (umaze) and ≥55% (medium-diverse);
   all seeds reported, none dropped.  **Exit code 1 = stop and report, do not
   launch DDPM/FQE.**
3. If base gate passes, launch DDPM and FQE training (4 GPUs, `%4`):
   ```bash
   sbatch --array=0-15%4 --export=ALL,N_SEEDS=8,SEED_START=135 scripts/stage130/stage136_antmaze_ddpm_seeds.sbatch
   sbatch --array=0-31%4 --export=ALL,N_SEEDS=8,SEED_START=135 scripts/stage130/stage136_antmaze_fqe_seeds.sbatch
   ```
   DDPM: 50k steps, 16 diffusion steps, hidden 256.  FQE: 15k steps, plain
   and CQL margin α=.005, reward shift −1, bootstrap 1−terminals.  Wait for
   16 `diff/fqe` checkpoints: 16 `diff_antmaze_*_s{135..142}.pt`, 16
   `plain/fqe_antmaze_*`, 16 `margin_a0.005/fqe_antmaze_*`.
4. FQE calibration gate (32 models):
   ```bash
   "$PY" -B scripts/stage130/stage136_antmaze_seed_fqe_calib.py --root "$root" \
     --out "$root/runs/stage136_antmaze/fqe_calibration_3b.csv"
   ```
   Must print `pass=32/32` and exit 0.  Plain: finite, q in umaze [−75,−35] /
   medium [−100,−50], TD<5.  CQL: finite, q ratio ∈[0.75,1.05], TD<5,
   `ood_gap>0`.  **Any failure = stop and report; no seed exclusion.**
5. DDPM sanity gate (B/R16 only, 64 resets per seed):
   ```bash
   sbatch scripts/stage130/stage136_antmaze_r16_probes.sbatch   # array 0-63
   # wait for 64 files under runs/stage136_antmaze/probes_3b_r16/raw
   "$PY" -B scripts/stage130/stage136_antmaze_r16_gate.py --root "$root" \
     --out "$root/runs/stage136_antmaze/r16_gate_3b.json"
   ```
   Must exit 0: mean umaze B ≥75%, mean umaze R16 ≥10%.  **Failure = stop and
   fix DDPM before causal evaluation.**
6. Full causal probes (8 seeds ×2 tasks ×4 parts ×16 resets = 64 jobs each):
   ```bash
   sbatch --export=ALL,PROTOCOL=short,START_MODE=early scripts/stage130/stage136_antmaze_holdout_probes.sbatch
   sbatch --export=ALL,PROTOCOL=dense1,START_MODE=early scripts/stage130/stage136_antmaze_holdout_probes.sbatch
   # wait for 64 short +64 dense files under runs/stage136_antmaze/probes_3b/raw
   ```
   Mid-start is secondary; if resources allow:
   ```bash
   sbatch --array=0-63%64 --export=ALL,PROTOCOL=short,START_MODE=mid,TASKS=medium_diverse scripts/stage130/stage136_antmaze_holdout_probes.sbatch
   sbatch --array=0-63%64 --export=ALL,PROTOCOL=dense1,START_MODE=mid,TASKS=medium_diverse scripts/stage130/stage136_antmaze_holdout_probes.sbatch
   ```
7. Locked 18-test Holm summary:
   ```bash
   "$PY" -B scripts/stage130/stage136_antmaze_holdout_summary.py --root "$root" \
     --out "$root/runs/stage136_antmaze/probes_3b/summary" \
     --family "$root/runs/stage136_antmaze/STAGE136_ANTMAZE_FAMILY.json" \
     --family-sha256 d802b5be677bdb0e44199423772e5b8a3cf0d782042ff89ce6e0bfa03ba4582b
   ```
   Expect `holm_family.csv`, `arm_summary.csv`, `per_seed.csv`,
   `contrasts_descriptive.csv`.  Family hash must match; summary validates
   all 8 seeds ×64 resets for both protocols before analysis.

## 3. State / files to preserve

- Completed data: `runs/stage136_cql_complementarity/`,
  `runs/stage136_idql_sfbc_dense1/`,
  `runs/stage136_cql_holdout_{short,dense1}/`,
  `runs/stage136_cql_holdout/`, `runs/stage136_antmaze/{base_eval,probes,plain,
  margin_a0.005,margin_a0.01,plain_100k,diff,iql}/`.
- Reports: `STAGE136_PHASE1_RESULTS.md`, `STAGE136_PHASE2_RESULTS.md`,
  `STAGE136_ANTMAZE_PILOT_RESULTS.md`, `STAGE136_ANTMAZE_PILOT_ERRATA.md`,
  `STAGE136_PROTOCOL.md`, `STAGE136_MUJOCO_CQL_HOLDOUT_PROTOCOL.md`,
  `STAGE136_ANTMAZE_PROTOCOL.md`, `STAGE136_ANTMAZE_PROTOCOL_ADDENDUM.md`,
  `STAGE136_PHASE_SUMMARY.md`.
- Figures: `docs/results/stage136_cql_complementarity/cql_structure_dense1.png`,
  `docs/results/stage136_antmaze/antmaze_pilot_success_physical.png`,
  `docs/results/stage136_cql_holdout/holdout_cql_results.png`.
- Do not change any locked protocol/family hash or arm/seed/start; any
  implementation bug found must be recorded in an erratum.  MuJoCo is frozen.
