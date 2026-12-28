# Reproducing the Stage 13.1 matched intervention experiments

Code base cfee6cb, evaluated on hep0 with Gymnasium 1.4.0, MuJoCo 3.3.4,
PyTorch 2.6.0+cu124 (CPU inference) and NumPy 2.2.6. No model training.
The code checkout and the results repository have different paths on this cluster.

- The original run is in ~/workspace/Diffusion-WorldModel-RL/runs/stage131_dose_causal_20261228a.
- The protocol was saved in that directory before the smoke checks and main evaluation.
- Slurm arrays 4360, 4361 and 4362 each have 20 shards with a cap of 4 running shards
  on each assigned node. Smoke output is separate and is never included in the analysis.
- Development seeds 84 to 89, two shards per model. Each shard holds 32 starts and
  each start has nine arms. Files in raw/ use one gzip JSON line per start.
  Meta files contain hashes of the actor, DDPM, done model, FQE and evaluation script.
  The done model is loaded by the original store and is not used for scoring.
- The tuple in each actions entry records step, candidate index, estimated Q advantage,
  distance from the policy action, acceptance (0/1), and a short hash of the first pool.
  Return is undiscounted. The discounted field begins at the first opportunity and uses gamma 0.99.
  F16s5 changes the spacing and end time, with only the number of scheduled opportunities fixed.

## Recompute tables from existing records

Run within a checkout containing scripts/stage130/dose_*. The commands target
an empty output directory. The previous comparisons require the original runs
of stage130 and stage131 in addition to the new measurements.

```bash
set -euo pipefail
root="$HOME/workspace/Diffusion-WorldModel-RL"
run="$root/runs/stage131_dose_causal_20261228a"
py="$HOME/.local/miniconda/envs/rl_stage42/bin/python"
out="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for part in prev dose; do
  "$py" scripts/stage130/dose_matched_summary.py --root "$root" --run "$run" --out "$out" --part "$part"
done
"$py" scripts/stage130/dose_first_gate.py --run "$run" --out "$out"
echo "$out"
```

An optional plot requires Matplotlib. Pass the directory containing paired.csv
to `python scripts/stage130/dose_matched_plot.py --dir DIRECTORY`. The Chinese
version additionally uses `--zh` with Microsoft YaHei installed.

## Re-run from the same checkpoints if required

First check cluster allocations, ongoing work and available slots on the three nodes.
Use a new empty run directory. The example assumes the same paths used on hep0.
The evaluation reads the project's original agents and evaluation helpers in the
stage13 checkout. The three arrays request CPU only.

```bash
set -euo pipefail
root="$HOME/workspace/Diffusion-WorldModel-RL"
run="$(mktemp -d "$root/runs/stage131_matched_XXXXXX")"
cp scripts/stage130/dose_matched.{py,sbatch} STAGE131_DOSE_MATCHED_PROTOCOL.md "$run/"
cd "$run"
mkdir logs
for i in 1 2 3; do
  first=$((20*(i-1)))
  last=$((first+19))
  sbatch -J s131dose -w "hepnode$i" --array="$first-$last%4" \
    -o "$run/logs/%A_%a.out" -e "$run/logs/%A_%a.err" --parsable ./dose_matched.sbatch
done
```

Recompute after 60 final gzip files exist and there are no partial files.
Set run to the new path during recomputation. Never mix shards across runs.

## Additional exploratory calculation

The A1 first-decision option was added as a secondary analysis after submission.
For a given seed and start the arm uses F1 when the best candidate's mean Q
is strictly above the policy value, otherwise B. Both continuations use the
same frozen policy. Thus A1 can be recovered without another simulation.
It is not an additional independent episode. The first-action observations
are simulator diagnostics and do not update the controller. Do not estimate
the efficacy of a gate from accepted episodes alone. The A1-B contrast includes
all starts, including those where the action did not change.

## Follow-up controls and exact file layout

Slurm arrays 4420, 4421 and 4422 ran the secondary controls. Use the same directory
as the completed first wave. The follow-up program checks all four model file hashes,
first pools, prefixes and the first up-to-eight burst decisions against F16.
To repeat the follow-up on a fresh reproduction of the original arms, run
the following from the checkout with the new run variable still set.

```bash
cp scripts/stage130/dose_followup.{py,sbatch} STAGE131_DOSE_FOLLOWUP.md "$run/"
mkdir "$run/followup" "$run/logs2"
(
  cd "$run"
  for i in 1 2 3; do
    first=$((20*(i-1)))
    last=$((first+19))
    sbatch -J s131ctrl -w "hepnode$i" --array="$first-$last%4" \
      -o "$run/logs2/%A_%a.out" -e "$run/logs2/%A_%a.err" --parsable ./dose_followup.sbatch
  done
)
```

After all 60 followup/ files exist, run the following on either the original
or the reproduced run with a fresh output directory.

```bash
"$py" scripts/stage130/dose_followup_summary.py --run "$run" --out "$out"
```

The two checksum lists captured from hep0 refer to summary/ there. To verify the
distributed tables by basename, use the files in docs/results/stage131_dose_matched.
They contain aggregate statistics and seed-level contrasts. Raw files stay on hep0.
