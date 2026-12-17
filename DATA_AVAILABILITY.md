# Data availability — Stage 11.9 / Stage 12.0

The GitHub branch `stage12.0-calibration-budget` contains the code, protocols,
reports, summary tables, review outputs, and paper draft. It intentionally does
**not** contain raw rollout shards, model weights, archive dumps, or the training
datasets.

## External transfer packages

Local transfer folder on the authoring machine:

```text
D:\code\stage12_transfer_20261217\
```

| File | Size | SHA-256 | Contents |
|---|---:|---|---|
| `stage12_artifacts.tar.gz` | 390.7 MB | `cc7067b521f49fde02558a5ce53d99ea1a0ee738a2b90fc04237e236d5aa01e7` | `stage118`, `stage119*`, `stage120_*` raw/model/review archives and summary snapshots |
| `stage12_datasets.tar.gz` | 236.7 MB | `9889630d3ed1beace6f4b0767e65f67766fafb835ff5a101e05450ceeb118005` | R05 training data: `data/stage104/walker2d` and `runs/stage115_local_rank_20261212/hopper` |
| `stage12_repo.bundle` | — | in `SHA256SUMS` | Git bundle of the final branch, for offline cloning |

The artifact package is the primary migration bundle. The datasets package is
optional: it is only needed to retrain R05 from scratch. R05–R08, X01/X02, and
the corrected R08 reanalysis can be reproduced from the model and raw archives
in the artifact package without retraining.

Verify:

```bash
sha256sum -c stage12_artifacts.tar.gz.sha256
sha256sum -c stage12_datasets.tar.gz.sha256
```

## What is in the artifact package

- `stage118/`: Stage 11.8 model/raw/repeat archives and summary files used by the
  old-model R03/R04/X01 analyses.
- `stage119/`, `stage119_p0/`, `stage119_r04/`, `stage119_walker/`: Stage 11.9
  R03, R04, P0 archives and summaries.
- `stage120_r05/`: R05 archive with 192 model checkpoints, configs, fit logs,
  smoke test, and code.
- `stage120_r06/`: calibration archive (768 shards, 36,864 episodes), choices,
  selection manifest, and frozen choices.
- `stage120_r07/`: deployment archive (384 shards, 24,576 episodes) and frozen
  choices.
- `stage120_x01/`, `stage120_x02a/`, `stage120_x02b/`: crossover and dose raw
  records, QA files, summaries, and code.
- `stage120_r08/`: original pre-correction analysis plus archive.
- `stage120_correction/`: corrected crossed-grid tables, review report, Figure 1,
  full review scripts, and `arrays.npz`.

The **corrected** primary values are Hopper **+203.69 [122.85, 267.05]** and
Walker2d **+56.43 [13.64, 106.69]**. The pre-correction numbers are retained only
for audit; the paper uses the corrected tables.

## Original host directories

Raw runs remain on `hep0` at `~/workspace/Diffusion-WorldModel-RL/runs/`:

```text
runs/stage118_range_20261215              132 MB
runs/stage119_p0_eval_20261216            0.5 MB
runs/stage119_p0_fqe_20261216             2.8 MB
runs/stage119_r04_prime_20261216           55 MB
runs/stage119_roles_20261215_1             64 MB
runs/stage119_roles_walker_20261216        72 MB
runs/stage120_r05_20261216                296 MB
runs/stage120_r06_20261216                109 MB
runs/stage120_r07_20261216                 78 MB
runs/stage120_r08_20261216                0.1 MB
runs/stage120_x01_20261216                 2.2 MB
runs/stage120_x02a_20261216                5.0 MB
runs/stage120_x02b_20261216                1.8 MB
```

R05–R08/X01/X02 archives are also present locally under
`docs/results/stage120_*` (untracked). The artifact package is a portable copy
of the selected Stage 11.8–12.0 results needed for migration.

## Restoring

1. Clone this branch (or `git clone stage12_repo.bundle`).
2. Extract `stage12_artifacts.tar.gz` into `artifacts/`.
3. Copy the `stage120_*` archives into `docs/results/stage120_*/` only if you
   need to re-run the corrected R08 input checks.
4. For R05 retraining only, extract `stage12_datasets.tar.gz` at the repository
   root.
5. Follow [REPRODUCE.md](REPRODUCE.md).

## Scope note

The archives prove file integrity and record the frozen analysis inputs. They do
not by themselves prove that no held-out return was inspected earlier; the
calibration/deployment split, frozen choices, and correction chronology are
documented in the reports and audit files.
