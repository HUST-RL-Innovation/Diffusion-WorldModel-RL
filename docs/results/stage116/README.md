# Stage 11.6 · Reproduction and evidence map

> This branch includes code, protocols, result tables and figures. Raw run archives and model weights are kept separately. Archive verification requires the corresponding local files.

The [Chinese report](../../../STAGE116_RESULTS.md) gives the main interpretation. The literature comparison（本地工作稿） separates neighboring work and the empirical contribution. The paper note（本地工作稿） is a standalone draft. All tabulated returns are raw MuJoCo returns, not normalized scores.

## Regenerate the tables and plots

Run the following from the project root. An unused destination prevents accidental reuse of files. Python 3.9+ with NumPy and Matplotlib is sufficient. Check archive hashes against the supplied manifest before extracting other copies. Only use trusted project archives.

```bash
python -B scripts/stage116/reproduce.py docs/results/stage116 runs/stage116_check
python -B scripts/stage116/figures.py runs/stage116_check runs/stage116_check/recomputed
python -B scripts/stage116/diagnostics.py runs/stage116_check runs/stage116_check/recomputed
```

The first command validates all three archives, file checksums, arm schedules, pairing, component sums, and the 13 CSVs using the raw records. Add `--previous path/to/unpacked/stage115` to check all 18 prior models against inputs.sha256. The smoke checks are excluded. Reward arrays end at termination or truncation. Differences retain all resets even when a policy never reaches a decision. In the curve plot, an ended rollout contributes zero additional reward. Active fraction at step k counts episodes that executed that step. The shaded bands are pointwise. The forest plot uses within-experiment simultaneous intervals.

| Frozen plan | Starts per task | Arms | Tables |
|---|---:|---:|---|
| [Time and continuation, direction gate](protocol.md) | 144 | 15 + 5 | [Contrasts](estimates.csv), [rates](rates.csv), [reset blocks](blocks.csv) |
| [Radius and direction](factor_protocol.md) | 96 | 9 | [Contrasts](factor_estimates.csv), [geometry](factor_audit.csv), [blocks](factor_blocks.csv) |
| [Reward labels](price_protocol.md) | 96 | 8 | [Contrasts](price_estimates.csv), [agreement](price_audit.csv), [blocks](price_blocks.csv) |
| [Timing replication](budget_protocol.md) | 144 | 6 | [Contrasts](budget_estimates.csv), [blocks](budget_blocks.csv) |
| [Matched network count](twin_protocol.md) | 96 | 12 | [Contrasts](twin_estimates.csv), [blocks](twin_blocks.csv) |

Each task uses the same three frozen Stage 11.5 triples. Reset IDs are shared across those actors and all methods within a cohort. Randomization of the first opportunity is shared by reset. Candidate seeds depend on actor seed, reset and absolute time. The simulator is reset for each method. Caching is limited to equal time, observation and base action within a reset. Subsequent states may differ. Our evaluation harness calculates extra diagnostics for arms that would not need them at deployment. Counts of interventions are algorithmic calls, never measured latency.

Columns lo and hi are nominal paired 95% bootstrap intervals. family_lo and family_hi use percentile tails of 0.025 divided by the number of planned comparisons in a family (12 or 16 including both tasks). Empty entries denote diagnostics. No adjustment across different stages or all adaptive hypotheses is claimed. We resample the 144 or 96 whole reset blocks 20,000 times, holding all three actors and both fit assignments inside a block. s46 to s48 are individual paired means. Reported uncertainty is conditional on these fitted models. Plan files are timestamped by the remote run and hashed before their respective tests. This is an internal freeze, not public preregistration.

The additional [diagnostics table](diagnostics.csv) was created after reviewing the curves. It recomputes paired differences at selected time points, the fraction of per-episode wins, and the reward-label by critic-count interaction. Its intervals are unadjusted and exploratory. It is separate from the 13 archived tables.

## Repeat simulation or training

Use the repository and Stage 11.5 inputs in [the prior reproduction guide](../stage115/README.md). The expected prior run root is `runs/stage115_local_rank_20261212` with models, code and hopper subfolders. The original offline splits and project code are external dependencies. Keep the same relative paths and compare the hashes in inputs.sha256 and price_frozen.sha256 after adjusting absolute paths. The previous training data are only needed if refitting critics or recreating offline calibration. Use the successful source under [scripts/stage116](../../../scripts/stage116). The original remote code snapshots are archived separately, including the initial failed twin_eval.py. Use twin_fixed.py for all capacity checks.

Original runtime was Python 3.10, NumPy 2.2.6, PyTorch 2.6.0+cu124 on CPU, Gymnasium 1.4.0 and MuJoCo 3.3.4. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. Each row lists a command relative to a new isolated run folder with subdirectories code, raw, models, cal, summary and logs, two levels below the repository root. Copy scripts/stage116 into the run's code folder. Run all inclusive indices separately and complete prerequisites before the next row. The original scheduler node flags are site-specific. The commands below work without Slurm.

| Command after python -B | Index i | Dependency |
|---|---|---|
| `code/stage116.py cal i` | 0–5 | Prior triples and validation data |
| `code/stage116.py timing i` and `code/stage116.py gate i` | 0–71 each | Prior triples and calibration for gate |
| `code/factor.py radius i` | 0–5 | Calibration |
| `code/factor.py factor i` | 0–47 | Fixed radii |
| `code/price_train.py i` | 0–11 | Prior triples and both splits |
| `code/price_eval.py i` | 0–47 | First-fit T and C |
| `code/budget.py i` | 0–71 | Prior triples |
| `code/twin_train.py i` | 0–17 | First-fit label metadata and splits |
| `code/twin_fixed.py i` | 0–47 | Both fit sets |
| `code/summarize.py . summary` | none | Main and gate |
| `code/followup.py . summary factor`, `code/followup.py . summary price` | none | Corresponding follow-up |
| `code/confirm.py . summary budget`, `code/confirm.py . summary twin` | none | Corresponding replication |

The main archive holds timing, gate and two excluded smoke records. The follow-up archive holds factor and price. The confirmation archive holds budget, twin, trained critics, calibration files, source snapshots, logs, job accounting and the full manifest. The separate [archive hash list](archives.sha256) covers the three packages. The first node was drained by Slurm after 24 main shards. Walker seed 46, reset 330000 reproduced identically on the replacement CPU node for both modules. Only pending indices were reassigned. Jobs 9752/9753 and 9787/9788 jointly cover the two modules. Jobs 9908/9909, 9963/9975 and 10025 cover geometry, labels and placement. The independent fits ran as 10084. The initial evaluation 10110 had a time-variable shadowing error before any complete output. Job 10165 corrected that name and used a fresh temporary suffix. Its 48 complete shards alone feed the last table. Failed partial files are excluded. The five summary jobs were 9915, 9994, 9995, 10111 and 10166.
