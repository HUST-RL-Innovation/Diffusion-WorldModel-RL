# Stage 11.8 · Reproducing adaptive action search

> This branch includes code, protocols, result tables and figures. Raw run archives and model weights are kept separately. Archive verification requires the corresponding local files.

[Results](../../../STAGE118_RESULTS.md) · [Frozen design](protocol.md) · [Pre-evaluation predictions](predictions.json) · [Code](../../../scripts/stage118) · [Archive hashes](archives.sha256)

## Verify the statistical analysis

Use Python 3.9+ and NumPy. The figure requires Matplotlib. Run from the repository root. The verifier requires a new destination and reads only the local archives and optional development tables.

```bash
python -B scripts/stage118/reproduce.py docs/results/stage118 runs/verified_stage118 --dev-summary docs/results/stage117
python -B scripts/stage118/verify_repeat.py docs/results/stage118 runs/verified_stage118
python -B scripts/stage118/scope.py runs/verified_stage118 docs/results/stage118
python -B scripts/stage118/plot.py docs/results/stage118
python -B scripts/stage118/matching_plot.py docs/results/stage118
```

The verifier checks the two archives and the internal files including 64 checkpoints, 48 training configurations, the frozen decisions and all 176 rollout shards. It checks the development tree, recomputes the 16 predictions, validates shared prefixes, opportunity counts, action choices and exchanged schedules, then recomputes nine CSVs. The optional development check recomputes 12 triples of mean returns from Stage 11.7. This verifies summaries against logs. Forward simulation requires the model code and environment. Treat model archives as trusted project inputs only.

* [Model means](seeds.csv) include all predictions and realized differences. B is the actor, L is local WM, F is full WM, A is capped consensus, C is uncapped consensus, G is greedy WM with actor fallback, Y swaps A sequences. T fixes a rule per task, P per leaf. M selects a fixed rule on separate calibration resets. Oracle picks from B, L, F by observed test mean and has no deployment interpretation.
* [Paired returns](blocks.csv) retain all seeds and 128 test resets per task. Each of the 2,048 rows contains seven evaluated arms plus exact fixed-arm lookups. [Aggregate table](summary.csv) reports equal-weight model means. Gap is the hindsight best fixed arm per seed minus the specified method. A state-dependent method can exceed this reference.
* [Contrasts](estimates.csv) give paired bootstrap intervals. Crossed intervals resample the eight seeds and 64 adjacent reset pairs separately. Fixed intervals only resample reset pairs. All resampling retains arm pairing. Adjusted intervals use 10 primary or five secondary comparisons within each task. T matches L for Walker2d and F for Hopper. Counts of signs refer to per-seed contrasts. Neither the datasets nor the development fit are resampled.
* [Execution counts](actions.csv) record opportunity slots, actual requests for candidate scoring including reused cache entries, executed modes, lengths and equal-return counts. Labels are branch choices. The F branch may execute an action in the nearest four. Cache hits and the nominal cap do not measure inference cost.
* [Calibration](calibration.csv) uses matched prefixes of 1, 4, 8, 16 and 32 resets. Each reset costs three simulator episodes per policy. [Diagnostics](diagnostics.csv) report directional hits and exploratory Pearson correlations across eight seeds.
* [Subset stability](subset_stability.csv) and [reselection](reselection.csv) are additional sensitivity checks. The former varies the common subset of the same 32 calibration IDs, using all singletons, 4,096 draws without replacement within each size 4, 8 or 16, and one full set. P10 and P90 describe subset variation on fixed tests. The latter resamples all 32 calibration IDs with replacement across policies, selects a rule again and independently resamples test dyads and policies. Discrete selection can make bootstrap inference unstable. These checks supply no new independent test data.

## Additional evaluation and attribution

The [follow-up design](repeat.md) was recorded after the first results and before the disjoint calibration and deployment grids were generated. verify_repeat.py reads a third [archive](repeat.sha256) into the same verification directory and checks five tables against all 256 extra shards. Run it once per new extraction. The original Stage 11.8 seeds.csv used the column names oracle and Oracle. For readers that ignore case, the published table and scripts use oracle_arm for the chosen label. The archive retains the original spelling. The verifier maps the header before comparing all values.

The [replication estimates](repeat_estimates.csv) compare 32-reset choices with the development constant, a calibration-pooled rule and frequency-preserving reassignment. Net-T includes the rewards earned during calibration. [Budget curves](repeat_budget.csv), [four batches](repeat_batches.csv), [per-policy choices](repeat_choices.csv) and [all permutations](repeat_permutation.csv) detail the comparisons. Intervals in the replication resample eight model bundles, four calibration batches and 128 deployment starts independently within each task. The same resampled policies enter the pooled and shuffled comparators. Per-deployment return is distinct from reward including calibration costs.

The additional scope.py analysis is post hoc. It regenerates [scope](scope.csv), [scope choices](scope_choices.csv) and [agreement](agreement.csv) from the verified records. Removing B from the selection set leaves two search ranges. The three-way and two-way decisions use the same collected calibration grid. ShuffleLF uses only the empirical two-way choices. The five simultaneous contrasts per task here use the same resampling scheme and separate random draws from the four-contrast replication. The leave-one-out checks reweight the seven remaining models and recompute the shuffle frequencies. These checks are descriptive. No additional environment data were used.

## Repeat model fitting and deployment

The hep0 run used Python 3.10.20, NumPy 2.2.6, PyTorch 2.6.0+cu124 on CPU, Gymnasium 1.4.0 and MuJoCo 3.3.4. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to one. The partition, node and interpreter in run.sbatch and freeze.sh are cluster-specific. Adjust them for another installation.

Use a fresh directory two levels below the repository root, such as runs/stage118_replica. Create code, logs, raw, summary, cal and models in it. Copy scripts/stage118 into code together with protocol.md. See inputs.sha256 in the raw archive for the original input paths and hashes. Model fitting needs the original Walker and Hopper splits, repository model code and Stage 11.5 FQE trainer. Repeating the development probes needs [Stage 11.5](../stage115/README.md) and [Stage 11.7](../stage117/README.md) under runs/stage115_local_rank_20261212 and runs/stage117_budget_bridge_20261214. Archived predictions and checkpoints suffice to start at the rollout step with the repository and the FQE loader.

Run inside the new directory. Replace i with each index. Complete every row before the next one. Keep the original raw and model archives separate from new runs.

| Command | Indices or purpose |
|---|---|
| `python -B code/fit.py i` | 0–15 actor and FQE, 16–31 ensemble, 32–47 DDPM |
| `python -B code/offline.py i dev` | 0–11 development probes |
| `python -B code/rule.py dev` | Fit the two development trees |
| `python -B code/offline.py i test` | 0–15 probes on fresh policies |
| `python -B code/rule.py predict` | Save predictions before running any simulator evaluation |
| `python -B code/evaluate.py i smoke` | 0–15 paired smoke checks |
| `python -B code/evaluate.py i test` | 0–127 formal test shards |
| `python -B code/evaluate.py i cal` | 0–31 independent calibration shards |
| `python -B code/summarize.py` | Validate and compute the planned tables |
| `python -B code/sensitivity.py` | Compute the two sensitivity checks |
| `python -B code/repeat.py i` | First create repeat/raw and repeat/summary. Indices 0–127 generate calibration episodes, 128–255 generate deployment episodes |
| `python -B code/repeat_stats.py` | Recompute the five additional tables |

The original freeze.sh additionally checked run-specific SHA-256 manifests and recorded the checkpoint hashes. The raw archive stores the manifests, Slurm log from the prediction job, code, rollout logs, job information and summary tables. Some calibration shards were requeued by Slurm during node launch. A shard is finalized only after a complete write. The analysis checks exact shard IDs, distinct reset ranges and a full matched grid. No smoke results enter the estimates.
