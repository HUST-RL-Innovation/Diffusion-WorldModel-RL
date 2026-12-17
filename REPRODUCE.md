# Reproducing Stage 11.9 and Stage 12.0

This branch (`stage12.0-calibration-budget`) contains code, protocols, reports,
summary tables, the corrected analysis, and the paper draft. Raw runs, model
weights, and archive bundles are external; see
[DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).

## 1. Clone and environment

```bash
git clone --branch stage12.0-calibration-budget \
  https://github.com/HUST-RL-Innovation/Diffusion-WorldModel-RL.git
cd Diffusion-WorldModel-RL
```

The original environment was Python 3.10.20 on Linux:
`torch==2.6.0+cu124`, `numpy==2.2.6`, `gymnasium==1.4.0`, `mujoco==3.3.4`,
`minari==0.5.3`, `matplotlib==3.10.9`. See
`docs/results/stage120_correction/environment-stage120.txt` and
`environment-pip-freeze.txt`. For CPU runs:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 2. Restore the external artifacts

From the transfer folder (see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)):

```bash
mkdir -p artifacts
tar -xzf stage12_artifacts.tar.gz -C artifacts
```

This restores `stage118`, `stage119*`, `stage120*` archives and review outputs.
Do not commit these files.

To make the corrected R08 analysis find its archives, copy the archive files
next to the branch summaries:

```bash
for s in r05 r06 r07 r08 x01 x02a x02b; do
  cp artifacts/stage120_${s}/stage120_${s}_results.tar.gz docs/results/stage120_${s}/
done
```

The optional datasets bundle is only needed to retrain R05 from scratch:

```bash
tar -xzf stage12_datasets.tar.gz -C .
# restores data/stage104/walker2d and runs/stage115_local_rank_20261212/hopper
```

## 3. Re-run the corrected R08 analysis

The original `scripts/stage120/bootstrap.py` is **not** the corrected version.
The corrected scripts are in `scripts/stage120/correction/`; their validated
outputs are in `docs/results/stage120_correction/review/`.

```bash
cd scripts/stage120/correction
python -B read_inputs.py /path/to/Diffusion-WorldModel-RL
python -B estimates.py
python -B verify_and_net.py
python -B figure.py
```

`read_inputs.py` checks archive SHA-256 values, reconstructs the crossed arrays,
and writes `arrays.npz`. `estimates.py` recomputes the primary, secondary,
leave-one, and cost tables; `verify_and_net.py` performs the independent
direct-index check; `figure.py` recreates Figure 1. Compare the generated files
with `docs/results/stage120_correction/review/`. The review README is
`docs/results/stage120_correction/论文就绪判断.md`.

## 4. R05–R08 and X01/X02

Extract the relevant R05 archive into its run directory:

```bash
mkdir -p runs/stage120_r05_20261216
tar -xzf artifacts/stage120_r05/stage120_r05_results.tar.gz \
  -C runs/stage120_r05_20261216
# archive contains code/, configs/, models/, fit/, logs/, smoke.csv, frozen protocol
```

R05 fit mapping: 0–47 actor+FQE, 48–95 world model, 96–143 diffusion policy;
48 models (Hopper/Walker, seeds 60–83); 192 `.pt` files. The archive's
`code/fit.sbatch` and `fit_code.sha256` record the run path and code hashes.
With the datasets bundle restored, run the 144 fit indices (24 concurrent
single-core jobs on the original host) using `code/fit_new.py` with the
appropriate `--repo` and `--run-dir`.

R06 calibration (768 shards, 36,864 episodes) and R07 deployment (384 shards,
24,576 episodes) archives contain `code/`, `raw/`, `JOB_MATRIX.csv`, frozen
choices, and logs. Their protocols are `scripts/stage120/frozen_protocol.md`
and the READMEs in `docs/results/stage120_r06/` and `stage120_r07/`.
R06 selection is produced by `code/selection.py`; R07 was run only after the
frozen choices hash was fixed.

X01 (old Hopper 52–59) and X02-A/B (new Hopper 60–83; old Hopper dose) archives
contain the crossover/dose code, raw records, QA files, and summaries. QA checks
are in `docs/results/stage120_x01/`, `stage120_x02a/`, and `stage120_x02b/`.
The old-model X01 weights use the actual LF32 two-way choices; the corrected
reanalysis is in `docs/results/stage120_correction/crossover.csv`.

## 5. Stage 11.9

Stage 11.9 code is in `scripts/stage119/`; reports are `STAGE119_*.md`; the
archives and summary tables are under `artifacts/stage119*`. Start from
`scripts/stage119/README.md`, `protocol.md`, and `r04_protocol.md`. The R03 role
exchanges, R04 independent W′/Q′ analysis, and P0 FQE-seed loop are separate
runs; their raw directories on the original host were under
`runs/stage119_*` (see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)).

## 6. Known boundaries

- R05–R08/X01/X02 were run on CPU; Slurm scripts are host-specific and need
  path/environment edits on a new machine.
- R06/R07 raw shards are archived; they are not needed for the corrected R08
  recomputation if `arrays.npz` is present, but are needed to re-extract episodes.
- The pre-correction R08 tables are in `docs/results/stage120_r08/precorrection/`
  and the pre-correction paper is in `ccfa-workfiles/stage120-paper/archive/`.
  The paper uses only corrected tables.
- The datasets bundle covers the R05 training data used by `fit_new.py`; public
  Minari datasets are not required for R05–R08 replication when the staged data
  and model archives are restored.
