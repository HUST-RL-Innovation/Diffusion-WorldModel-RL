# Stage 13.0 RATS Stage 1 protocol (dev seeds 84–89 only)

2026-12-26, written before RATS evaluation results. Dev seeds 84–89; no holdout
96–107 is used in Stage 1.

## Hypotheses and predictions

1. **M1-1, ensemble resolution**: 5 independent FQE members (per-member bootstrap
   stream, distinct initialisation) will replace the unstable two-network
   `|Q1−Q2|` ratio. On 200k standard most safe candidates should have
   `Z = (μ(a*)−μ(a_B))/(σ(a*)+σ(a_B)) < 1`; on 12k there should be a heavier tail
   `Z > 1.5–2`.
2. **M1-2, RATS core**: with Filter-Before-Argmax (5-member WM spread + done risk),
   ensemble LCB `μ−βσ`, dimensionless LCB(a*) > UCB(a_B), and event-triggered
   cooldown `c=5` (no cap2):
   - 200k dense1 should stay within ±30 of B without catastrophic loss;
   - 12k Hopper should recover at least +90 vs B (vs G0_L+cap2 +15.7), Walker
     should remain positive;
   - beta will be selected on dev standard/dense5/dense1 and then frozen.
3. **M1-3, proposal alignment**: local trust-region should reduce selected
   distance toward 0.05–0.20; AWR-DDPM is tested only if the local TR alone does
   not improve the 200k medium ceiling. Positive-gain main arena is
   `medium-replay` (Stage 2), not single-peak `medium`.

## RATS configuration (pre-registered defaults)

- candidate pool: anchor + 8×N(a_B,0.05²) + 8×N(a_B,0.15²) + 16 DDPM samples
  (K_L=16, K_F=16);
- WM safety: `spread(a) ≤ 1.05·spread(a_B)+1e-5`, `p_done(a) ≤ p_done(a_B)+1e-5`;
  anchor always safe;
- 5-member FQE: `μ=mean(Q_m)`, `σ=std(Q_m, unbiased=True)`;
- action: argmax over safe of `LCB=μ−βσ`; override only if `LCB(a*) > UCB(a_B)+1e-6`;
- cooldown: after an override, execute a_B for c=5 steps; no cap2;
- beta sweep: 0.5, 1.0, 1.5, 2.0; one global beta for both tasks.

## Decision criteria

- M1-1: report Z distributions and tail fractions on 12k vs 200k standard; if
  distributions do not separate, stop breadth and inspect ensemble diversity.
- M1-2: choose one beta (same for both tasks) with no catastrophic 200k dense1
  collapse and 12k gain at least comparable to / better than G0_L+cap2. Compare
  against dev G0_L+cap2 values; report 95% paired bootstrap CIs.
- M1-3: compare Proposal-TR vs DDPM vs mixed pool on 200k standard and 12k
  standard; do not claim AWR-DDPM unless trained.
- All Stage 1 results are dev-only; holdout is reserved for Gate 3.
