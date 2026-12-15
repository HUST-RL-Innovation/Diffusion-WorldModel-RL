# Stage 11.7 · Reproduction guide

> This branch includes code, protocols, result tables and figures. Raw run archives and model weights are kept separately. Archive verification requires the corresponding local files.

[Main results](../../../STAGE117_RESULTS.md) · [Frozen design](protocol.md) · [Code](../../../scripts/stage117) · [Model and trajectory checksums](archives.sha256)

## Offline verification

Use Python 3.9+ and NumPy. The plot also needs Matplotlib. Run from the project root and choose an unused output folder.

```bash
python -B scripts/stage117/reproduce.py docs/results/stage117 runs/verified_stage117
python -B scripts/stage117/verify_followup.py docs/results/stage117 runs/verified_stage117
python -B scripts/stage117/plot.py docs/results/stage117
```

Use only the trusted archives generated for this project. The verifier checks hashes, refuses non-regular archive members other than directories, and rebuilds [the estimates](estimates.csv), [new-seed blocks](blocks_new.csv), [old-seed blocks](blocks_old.csv) and [first decisions](first_actions.csv) from the 96 formal shards. Pass `--previous path/to/stage115` with an unpacked prior run to verify all 18 inherited models. Smoke episodes are excluded. Summaries are conditional on three fitted actors per cohort. Consecutive reset pairs form the resampling units to preserve the exchange of schedules. The group sizes are 128 resets and 64 paired clusters per task per cohort. A family contains planned comparisons across both tasks. Blank adjusted bounds mark secondary checks, not zeros.

Raw records contain seed, reset, start, initial scores and proposals when reachable, policy reward sequences, first-prefix hashes, bit masks, action probe spans and executed events. Bit k indicates an intended intervention at start + 5k. Each event stores the opportunity number, a state and proposal hash, and the selected action index. Only continuing arms on the new seeds store post-failure summary fields in addition to the complete standard rewards. The default environment was stepped in parallel through its first termination and verified transition by transition. After that point the diagnostic rollout uses the same scheduling rule to the 1000-step cap. Its post-failure total and healthy bonus can be checked against stored totals. Full post-failure state traces require replay in the simulator.

## Model inputs

The prior run must live at `runs/stage115_local_rank_20261212`. See [Stage 11.5](../stage115/README.md) for the prior offline splits and scripts. The file inputs.sha256 in the archive records the original trainer, config and checkpoint hashes. Prior models and full offline splits are external inputs. Reuse the same relative layout. The training job on hep0 used Python 3.10.20, NumPy 2.2.6, PyTorch 2.6.0+cu124 on CPU, Gymnasium 1.4.0 and MuJoCo 3.3.4. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1. Use a fresh folder such as `runs/stage117_replica`, two levels below the root, with code, logs, raw, models and summary subdirectories. Copy scripts/stage117 into its code folder. The node, partition and interpreter in run.sbatch are cluster-specific.

Run from that new directory, replacing i with each index. The first row can be skipped when using the archived models folder.

| Command | Indices and role |
|---|---|
| `python -B code/fit.py i` | 0–11 residual ensembles, 12–17 actors followed by FQE, 18–23 proposals |
| `python -B code/bridge.py i smoke` | 0, 48, 24, 32, 40, 72, 80, 88 on excluded resets |
| `python -B code/bridge.py i eval` | 0–95, one task, one training seed and 16 reset seeds per index |
| `python -B code/summarize.py . summary` | After all 96 shards finish |

Original Slurm jobs were 10375 for training, 10400 and 10402 for smoke tests and 10401 and 10403 for formal evaluation. Initial aggregation job 10478 detected five Walker2d records with more stored decisions than could occur within the standard episode. These decisions all belonged to the diagnostic continuation. The raw data and rewards were unchanged. Job 10507 verified all recorded calls but counted only those before the standard stopping point. The successful analysis is distributed as scripts/stage117/summarize.py and archived as code/verified_summary.py. The first version is preserved only in the raw archive. The original model archive contains the 30 new checkpoints, their configuration and training logs. The raw archive contains the inputs manifest, the code used for evaluation, scheduler logs, recorded decisions and summary tables. The two hash manifests for frozen fitting and evaluation were created before the respective runs.

## Follow-up experiments

The second verification command above reads the separate [follow-up hash list](followup.sha256), extends the verified directory with the new records and recomputes seven files. The [component exchange experiment](cross_protocol.md) uses new resets with all eight role combinations within each seed pair. In the [cell table](cross_cells.csv), actor identifies the joint actor and matched Q role. First-state distance and score agreement in [reset-level data](cross_blocks.csv) are conditional on reaching the first event. [Component shifts](cross_effects.csv) subtract the old role from its replacement while holding other roles fixed and then averaging. E, D and B controls are repeated for ease of pairing, with no claim of independent observations. Each of 64 resets per task has three paired fits, two actor levels and 21 distinct policies per actor level. This gives 16,128 additional episodes. The [continuation check](continuation.md) replays 3,072 existing timing episodes and stores the health flags, post-failure rewards and verified decision IDs. See [means](continuation_estimates.csv) and [per-reset checks](continuation_blocks.csv).

The [Hopper role separation](role_protocol.md) used a further 96 resets to test whether changing the deployed controller or the evaluation policy explains the earlier shift. In [role estimates](role_effects.csv), level 0 denotes the old seed and 1 denotes its replacement. The columns of [role blocks](role_blocks.csv) identify the actual seed of each role. The deployed actor also supplies the anchor for the nearest four. The evaluator includes the policy used in imagination for WM. Each of 96 resets has 24 cells and four arms, adding 9,216 episodes. Invoke code/role.py once per index 0–71 then run `python -B code/role_summary.py . role_summary`. The corresponding jobs were 10654 and 10703.

To regenerate these modules after the main simulations, run code/cross.py once per index 0–95 and code/continuation.py once per index 0–47. Then run `python -B code/cross_summary.py . cross_summary` and `python -B code/continuation_summary.py . continuation_summary`. Jobs 10508 and 10509 covered the crossover, 10535 aggregated it, 10572 and 10573 replayed the old actors and 10617 summarized them. Both follow-ups are motivated by the main results, with their own plans frozen separately. They are not independent replications over training seeds.

## Reading the tables

B is the actor alone, U a uniform choice from the nearest four early, E early FQE, D delayed FQE, V spaced FQE, A adaptive FQE, and Y replay of the paired A schedule. WE, WD, WA and WY replace the action scorer with two-step planning, keeping the same final Q. W0 uses early planning without disagreement. Q4, Q32, W4 and W32 are early searches using the first four or all 32, with FQE or planning. All nontrivial arms sample 32 actions per call. A and WA have a separate small cost for probing Q before deciding whether to call the proposal model. Code evaluates all 32 scores to control for the computational path, including scores later masked away.

The columns mean, lo, hi denote the paired point estimate and nominal percentile interval. adjusted_lo and adjusted_hi use 20,000 paired bootstrap draws with tails 0.025 divided by the number of planned tests in the corresponding family. s46–s51 are observed means by actor. The timing interaction subtracts E−D from WE−WD. The stop contrast subtracts the no-termination gap from the default gap. The no_bonus diagnostic subtracts the recorded healthy bonus from the extended returns, preserving the simulated actions. The first_actions table omits states that did not reach the first opportunity. No such filtering is applied to the primary outcome.
