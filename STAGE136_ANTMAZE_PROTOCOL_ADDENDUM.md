# Stage 13.6 AntMaze Phase 3B protocol addendum — evaluation implementation lock

2026-12-31 20:38 CST · branch `stage13.6-ccfa` · written **before** any Phase
3B seed finished IQL training and before any 3B probe run.  The substantive
pre-registration (`STAGE136_ANTMAZE_PROTOCOL.md`, commit `1f9d81a`) is
unchanged; this addendum only locks the evaluation/analysis implementation
hashes that were written after the protocol commit.

- Locked core probe (already in the protocol): `antmaze_causal_probes.py`,
  SHA-256 `89567fdc4b00044cf1b4a85c6bff1aeef8d0ac5065fee4049d14442c344d0d23`.
- New 3B launcher reuses the core `run_episode` unchanged and maps
  `(seed, task, part)` to the new-seed model paths:
  - `stage136_antmaze_holdout_eval.py` — `55d7312deace2db9921c80cc586155633b6936ac6c7d5215310f4159a9f3c05d`
  - `stage136_antmaze_holdout_summary.py` — `28857d34b3b391876ba3bab0be5361852aa0ba1469650a8f1cbce435188d2f91`
  - `stage136_antmaze_holdout_probes.sbatch` — `5d849e56866006bb23a3085625b9cc41b0464f355183531fdc3fa095aa611396`
- Analysis: two-level paired bootstrap over 8 seeds ×64 resets (20,000; RNG
  13606), family pass with SHA check against
  `d802b5be677bdb0e44199423772e5b8a3cf0d782042ff89ce6e0bfa03ba4582b`,
  Holm α=.05 across the 18 tests.  `stall_all_rate` is the mean of the binary
  per-episode `stalled` indicator; `flip_frac` is mean episode flip fraction.
- 3B raw directory: `runs/stage136_antmaze/probes_3b/raw`;
  summary files: `holm_family.csv`, `arm_summary.csv`, `per_seed.csv`,
  `contrasts_descriptive.csv`.
- 3B IQL array (16 jobs, s135–s142) was submitted at 20:32 and was still
  pending at this lock; no 3B probe has been launched.

## Addendum 2 (22:28 CST): gate/training scripts prepared, no 3B result read

At this point four 3B IQL jobs were running (s135–s138; ~100k–163k/1M) and 12
were pending; no 3B IQL checkpoint or base evaluation existed, and no 3B
DDPM/FQE/probe was launched.  The following next-step scripts are added under
the same pre-registered gates (hashes locked before any 3B result):

```text
22fccae33b5e9d07bf3591fbb4c7628b488378d1ca96e08b619327bc04df2d2e  stage136_antmaze_base_gate.py
12bc28c11ac749f45049dc1a5a370636530d9b601af51f97c8d50cace155488a  stage136_antmaze_r16_probes.sbatch
8708a9977854b1e12dd7cbb85ed8710907c27cb4adc2313d44109d3f068f3d36  stage136_antmaze_seed_fqe_calib.py
abab0ea61371a2c9b17f8de049aacda71367e37464d0ec57c3a18d397353f611  stage136_antmaze_r16_gate.py
f39fa0026ff0cea3c966b0fcea0064e497d967b83edf2b311a5fe514278f7c0c  stage136_antmaze_ddpm_seeds.sbatch
38433a6a99deb801f993d57765ab7ec536d5813cdad433125573d8736c00ccf1  stage136_antmaze_fqe_seeds.sbatch
4aa0054e9c2e67e4e8fcb4c4d62b8ce3bb1f6e97066965237f7c23ff359f0428  stage136_antmaze_base_eval.sbatch
4b2bd057554e2fbdbfff627451a42ac0517a823d76a56688314e45ca8bcce3dd  make_stage136_antmaze_diff_configs.py
```

Execution order remains strict: IQL complete → base admission gate (mean
umaze ≥75%, medium ≥55%) → 3B DDPM/FQE (15k, α=.005) → 32-model calibration
gate → B/R16-only DDPM sanity gate → full short/dense probes → 18-test Holm
summary.  Any failed gate stops the downstream steps and is reported.

## Addendum 3 (22:25 CST): automated gatekeeper, same locked gates

Because the 16 IQL jobs take ~8–9 h in the shared GPU queue, a small CPU
Slurm job on `hepnode0` (`stage136_3b_orchestrator.sbatch`) runs the same
locked sequence automatically and stops on the first failed gate.  It only
submits child jobs; it changes no gate, arm, seed, metric, or family.  Status
is written atomically to `runs/stage136_antmaze/3b_pipeline_status.json` and
logged under `runs/stage130/logs/s136_3b_orch_*.out`.  A failed base,
calibration, or R16 gate is terminal; the orchestrator does not launch the
next stage.

```text
f499dfe3cd7662acec8056ebbdc902c29d067a581d4c611f5b2ff926343d7afd  stage136_3b_orchestrator.py
606c0a56421be340ebdb2fae2a60a5d7fef1b1f6ff3261690b00c55d5ca48aa0  stage136_3b_orchestrator.sbatch
```
