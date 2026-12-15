# Stage 11.5 | Direction control at matched radii

Follow-up motivated by inspecting the two completed primary closed-loop summaries on 12 December. Freeze this design before running it. Fresh reset seeds 310000–310095 in Walker2d-v5 and 320000–320095 in Hopper-v5. Retain all three new models, including poor performers. Use 96 resets per target, five arms, identical scheduling, action generation and final reward definition to the main study. Smoke episodes are separate. Do not pool this follow-up with the original cohorts.

At each intervention use the 32 DDPM proposals from that state and take the four closest to IQL. For a negative control retain these four Euclidean radii and independently replace each direction by a uniform unit vector conditioned on the resulting action lying in the action box. Draw Gaussian vectors, normalize, reject out-of-range proposals and use the first feasible vector. Reject a failed shard on exhausted sampling rather than clipping actions or silently dropping the episode. An exactly zero radius stays at the baseline. Log maximum realized radial error and check it is below 0.00001. All arms share the initial state and candidate generation stream. The directions and radial distances are matched across methods only to the extent they share a state. Once they diverge the matching is within each current state's counterfactual candidate construction.

Run direct IQL, local DDPM with matched FQE, direction-randomized local with matched FQE, local DDPM with uniform choice, and direction-randomized local with uniform choice. Match the rank of the random draw by seed and time. Only the matched actor's FQE is used. No historical score selection.

Prespecify four paired contrasts per task, one eight-test family. Use 20,000 shared-reset bootstrap samples, equal target weights, individual 99.375% intervals conditional on checkpoints, and report each target separately.

1. Local DDPM with FQE minus randomized directions with FQE.
2. Local DDPM with uniform choice minus randomized directions with uniform choice.
3. Difference of those contrasts, i.e. the interaction between direction source and ranking.
4. Local DDPM with FQE minus direct IQL on these new reset seeds.

Report randomized directions with FQE minus direct IQL descriptively. A result here can address the direction information supplied by this proposal at fixed radii. The randomized alternative still uses DDPM radii and does not demonstrate a diffusion-free solution. The fixed-state comparisons concern eligible actions, while the main outcome concerns repeated intervention at the policy's own states.
