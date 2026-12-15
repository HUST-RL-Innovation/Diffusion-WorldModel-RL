# Stage 11.5 reproduction

> This branch includes code, protocols, result tables and figures. Raw run archives and model weights are kept separately. Archive verification requires the corresponding local files.

The [results report](../../../STAGE115_RESULTS.md) describes each cohort. The raw archive includes runs from hep0 on Python 3.10.20, PyTorch 2.6.0+cu124 on CPU, Gymnasium 1.4.0, MuJoCo 3.3.4, NumPy 2.2.6 and Minari 0.5.3. The local recomputation used Python 3.9.13 and NumPy 2.0.2. The dated protocols are internal records. They document when each contrast was chosen.

## Offline verification

Run from the repository root in Bash. Use a fresh output directory. The summary scripts need NumPy. Plotting adds Matplotlib.

```bash
set -euo pipefail
out=$(mktemp -d)
archive=docs/results/stage115/hep0_stage115_20261212.tar.gz
echo "2c0cc89c0fa1b7fb4a8b0078592e6d4ccf1fa8408904fbd5505c7ea38063c2be  $archive" | sha256sum -c -
tar -xzf "$archive" -C "$out"
(cd "$out" && sha256sum -c manifest.sha256)
python scripts/stage115/stage115_summarize.py "$out/raw" --out "$out/recomputed"
python scripts/stage115/stage115_summarize_directions.py "$out/raw" --out "$out/recomputed"
python scripts/stage115/stage115_plot.py "$out/recomputed"
```

The two statistical scripts check complete evaluation grids, the schedule, intervention indices, matched prefixes, early terminations and first scores. Each raw line is one policy/reset pair with outcomes for all its arms. The branch files contain action index 0–31 returns and a separate control. First-event scores and recorded observations permit independent checks. Later interventions log choices and distances. A full trajectory replay requires the simulation environment.

The archive also contains the original launchers, which used the environment variable `STAGE115_CODE_DIR`. The installed launchers default to the versioned `scripts/stage115` folder. Its FQE trainer extends the frozen Stage 11.3 runner with explicit source, data and fitting seed arguments. The original Stage 11.4 verifier checks the hash of the earlier trainer in its original path.

## Full reproduction on hep0

The paths below assume the existing Stage 10.4 Walker2d splits, Stage 10.4 diffusion checkpoints 43 and 44, Stage 10.7 IQL checkpoints 43–45, and the three Stage 11.3 FQE checkpoints in `runs/stage113_walker_fqe_20261212`. The archive contains copies of the external model inputs under `source_inputs/` and hashes of the original files in `upstream.sha256` and `version.sha256`. The code uses the repository's model definitions. The public training datasets are external. Follow the Stage 10.4 episode split when regenerating Walker2d data. Place Hopper Medium-v0 in the Minari tree under the new run as shown below. The original experiment used the [Farama Hopper data file](https://huggingface.co/datasets/farama-minari/mujoco/blob/1e1deee414e6e08a4c99d729a8ad40dd12baa64c/hopper/medium-v0/data/main_data.hdf5).

```bash
set -euo pipefail
repo="$PWD"
run=$(mktemp -d "$repo/runs/stage115_repro_XXXXXX")
mkdir "$run"/{raw,logs,models}
export STAGE115_CODE_DIR="$repo/scripts/stage115"
export PYTHON_BIN="$HOME/.local/miniconda/envs/rl_stage42/bin/python"
export MINARI_DATASETS_PATH="$run/minari"
"$PYTHON_BIN" -c "import minari; minari.download_dataset('mujoco/hopper/medium-v0')"
echo "17c1b07d01ce461bb9b2866ad0356c542678b66b886b5ed6c066733a75c52c84  $MINARI_DATASETS_PATH/mujoco/hopper/medium-v0/data/main_data.hdf5" | sha256sum -c -
cd "$run"
job="$repo/slurm/stage115_cpu.sbatch"
prep=$(sbatch --parsable "$job" "$repo" "$run" prepare)
walker=$(sbatch --parsable --array=0-2 "$job" "$repo" "$run" fit walker)
refit=$(sbatch --parsable --array=0-8%6 "$job" "$repo" "$run" fit refit)
hopper=$(sbatch --parsable --dependency="afterok:$prep" --array=0-2 "$job" "$repo" "$run" fit hopper)
for task in walker hopper; do
    dep="$walker:$refit"
    if [[ "$task" = hopper ]]; then dep="$hopper"; fi
    testid=$(sbatch --parsable --dependency="afterok:$dep" --array=0,12,24 "$job" "$repo" "$run" smoke "$task")
    audit="$repo/slurm/stage115_branches.sbatch"
    testbr=$(sbatch --parsable --dependency="afterok:$testid" --array=0,12,24 "$audit" "$repo" "$run" smoke "$task")
    main=$(sbatch --parsable --dependency="afterok:$testbr" --array=0-35%12 "$job" "$repo" "$run" evaluate "$task")
    sbatch --dependency="afterok:$main" --array=0-35%8 "$audit" "$repo" "$run" evaluate "$task"
done
```

After both sets of main jobs finish successfully, submit the two follow-ups from the same run directory.

```bash
version="$repo/slurm/stage115_versions.sbatch"
direction="$repo/slurm/stage115_directions.sbatch"
testv=$(sbatch --parsable --array=0,12,24,36,48,60,72 "$version" "$repo" "$run" smoke)
sbatch --dependency="afterok:$testv" --array=0-83%12 "$version" "$repo" "$run" evaluate
testd=$(sbatch --parsable --array=0,8,16,24,32,40 "$direction" "$repo" "$run" smoke)
sbatch --dependency="afterok:$testd" --array=0-47%12 "$direction" "$repo" "$run" evaluate
```

Once those tasks finish, run both statistical scripts on `"$run/raw"` and use a new summary directory. Original Slurm jobs were 9362–9365 for preparation and fitting, 9376–9377 and 9380–9381 for pilot checks, 9392–9395 for main and branch evaluations, 9474–9475 for versions and 9631–9632 for directions. Only files matching the evaluation patterns enter the estimates.
