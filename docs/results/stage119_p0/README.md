# P0 — FQE-seed disagreement, regret and closed-loop K sweep

Main report: [STAGE119_P0_RESULTS.md](../../../STAGE119_P0_RESULTS.md)

Fixed Hopper actor 52; five independent FQE evaluators (fit seeds 13000–13004);
K=4,8,16,32. Pairwise agreement falls with K and branch selection regret rises;
closed-loop return improves from K=4 to K=16 and does not fall significantly at
K=32. The full chain "disagreement → regret → actual loss" is not supported.

Files: audit pools/agreement/summary; closed-loop shards and summaries; protocol;
`stage119_p0_results.tar.gz`. Raw eval run:
`~/workspace/Diffusion-WorldModel-RL/runs/stage119_p0_eval_20261216`.
