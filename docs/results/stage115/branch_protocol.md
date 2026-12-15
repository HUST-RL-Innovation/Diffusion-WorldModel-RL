# Stage 11.5 | Matched first-intervention diagnostic

This is a secondary diagnostic specified separately during offline training, before examining any Stage 11.5 evaluation outcomes. It reuses the main evaluation resets and is dependent on those results.

Take the first scheduled intervention from every target-reset pair in the main grid. Count early terminations and report coverage. Replay the IQL action prefix with the same reset and verify the saved baseline action, observation, matched FQE values and all 32 diffusion actions. At this fixed state evaluate each of the 32 first actions and a direct-IQL control, followed by deterministic target IQL. Record discounted returns with gamma 0.99 over at most 80 steps, respecting termination and truncation. No tuning on these outcomes. All branches are simulated. The fitted Q targets a longer discounted horizon, so disagreement measures usefulness for this window.

For the four-nearest, first-four and full candidate sets, compute conditional on the exact same realized pool:

- Return of a uniform draw in expectation, and of the maximal FQE candidate, each relative to direct IQL.
- Ranking gain = realized return selected by FQE minus the within-set mean. The same-pool best minus that mean describes the available improvement.
- Contrast in ranking gain between near and first-four. Decompose their average selected-return difference exactly into a difference in uniform returns plus a difference in ranking gains. Control actions cancel from both.
- Fraction of comparable within-set action pairs in which Q and realized return agree on order. Half credit for predicted ties, skip realized ties.

Report descriptive 95% paired intervals for the two decomposition terms, the total selected-return contrast and each set's ranking gain. Weight target models equally and resample the shared reset blocks 20,000 times. Use only reset blocks with all three targets reaching the scheduled intervention for paired diagnostic aggregation, report missing counts. No exclusion from complete-episode analyses. No new cross-task confirmation claim based on these diagnostics.
