# Stage 11.5 | Local action ranking on fresh policies

Design frozen on 2026-12-12 before training and before observing the evaluation cohorts. This is a local protocol record. Stage 11.4 informed the period, neighbourhood size, and the historical transfer hypothesis.

## Data and policies

Use the Minari medium-v0 Walker2d and Hopper logs, first 90% of episodes for training and last 10% for validation rounded as in Stage 10.4. Use the dataset-native Walker2d-v5 and Hopper-v5 environments. Stage 11.4 used Walker2d-v4, so a change from its results could also reflect simulator version. Report environments separately. The pre-existing Walker2d source policies 43–45 and original source critic 45 stay frozen.

Each environment gets three freshly trained IQL-style actors and DDPM proposals (46, 47, 48). Reuse the Stage 10.7 IQL setup, 12,000 updates, the Stage 10.4 diffusion setup, 10,000 updates with minimum validation denoising loss, and the Stage 11.3 direct FQE setup, 30,000 updates with the final checkpoint, matching the actor seed. Train nine additional Walker2d FQEs, crossing old source policies 43, 44 and 45 with new fitting seeds 101, 102 and 103. Within a fitting seed, source policies share critic initialization and minibatch order. The unrestricted historical selection of source 45 used earlier simulator returns. No source selection, tuning, exclusions for poor returns or cross-task pooling in this cohort.

## Test

Each target uses 144 fresh resets per task, 290000–290143 on Walker2d and 300000–300143 on Hopper. Smoke runs below these ranges are excluded. Measure undiscounted complete-episode return until termination or the 1,000-step time limit. Keep episodes that end before the first intervention. A common reset-dependent start in steps 5–24, then every fifth step, reproduces the earlier intervention schedule. All other actions come from the deterministic target IQL actor. Use 32 DDPM proposals for every intervention. Pair DDPM noise and rank draws by target, reset and time. At the first intervention the state and pool must match across arms. Subsequent inputs follow each policy's own trajectory.

For each target run direct IQL, the nearest single proposal, uniform among the four nearest, matched FQE among the four nearest, uniform among the first four, matched FQE among the first four, and matched FQE among all 32. The first four form an exchangeable unfiltered subset of the same draw. Use Euclidean action distance to the target IQL action. All FQE choices maximize the score only over eligible actions. The factorial comparison uses identical candidate generation and four eligible actions. Candidate scoring uses direct Q. The intervention has no model rollout. The restricted and unrestricted procedures can differ in the size of the executed action change.

## Locked comparisons

Average paired raw-return differences over the three deployed actors with equal weight within each reset. Resample the 144 common reset blocks jointly across actors and arms 20,000 times. Use percentile intervals conditional on the trained models, plus per-actor effects. No extrapolation to a population of retrained agents from the reset intervals.

In each environment record four primary comparisons (eight total), with individual 99.375% intervals for Bonferroni family coverage of at least 95% under the bootstrap approximation.

1. Local FQE minus local uniform. This measures the return effect of ranking within the neighbourhood.
2. Local FQE minus first-four FQE. This compares locality at equal eligibility.
3. Local FQE minus direct IQL. This measures deployment benefit over the frozen actor.
4. (Local FQE minus local uniform) minus (first-four FQE minus first-four uniform). This tests whether locality changes the effect of ranking, allowing for the effect of locality alone.

Report comparisons with nearest and full-pool FQE, first-four vs full-pool FQE, per-actor win rates, paired medians, lengths and intervention magnitudes descriptively. Claim a positive effect across both tasks only when the corresponding adjusted lower bounds exceed zero in both. Report adverse effects and inconclusive results.

## Historical source follow-up on Walker2d

Run ten further local scorers on each new Walker2d target with the identical schedule and random streams. One is the historical FQE 45. Nine use the crossed refits. Compare (i) historical 45 vs direct IQL, (ii) historical 45 vs target-matched local FQE, (iii) equal-weight mean return of the three refits of source 45 vs the six refits of sources 43 and 44, and (iv) historical 45 vs the three refits of source 45. Use paired 98.75% intervals within this separate family of four. Display every source-by-fit cell. Averaging returns describes policies evaluated separately. A favourable result for the historical checkpoint alone cannot establish a reliable source effect. No extrapolation to other tasks from this transfer follow-up.

Save episode-level returns, intervention choices, first pools and scores, model hashes, training logs and task status. Fail closed on missing cells, duplicated inputs, inconsistent first decisions or nonfinite data. A restart may replace a failed shard with the identical protocol.
