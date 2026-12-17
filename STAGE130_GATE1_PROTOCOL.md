# Stage 13.0 Gate 1 protocol (pre-result)

Fixed before inspecting Stage 13 model returns. The purpose is to decide whether
the Stage 12.0 model-dependent search-range phenomenon survives the four
artifact fixes from the roadmap, or whether one of those fixes removes it.

## Design

- Seeds **84–95**, 12 per task (Hopper-v5, Walker2d-v5); 24 model bundles.
- Components: IQL actor (200k), Twin-Q FQE (100k, independent q1/q2), WM
  (30k, done head and matched no-done ablation), DDPM proposal (50k).
- Calibration: 32 starts, resets 660000–660031, B/L/F, standard protocol.
- Test: 64 starts, resets 650000–650063, B/L/F.
- Protocols:
  - standard: stride 5, 16 opportunities;
  - dense5: stride 5, no 16 cap (up to 200);
  - dense1: every step (up to 1000), 6-seed pilot (84–89) with 64 starts.
- Primary calibration selector: LF32. Shuffle preserves the 12-model F
  frequency. Matching contrast is the mean of `(z_i − p)` times per-model
  `F−L` over test starts. Bootstrap resamples 12 models (20,000, seed 119120);
  report point estimates and 95% intervals.
- F−L heterogeneity: per model mean test F−L; count F-wins; report sign
  composition, mean, and distribution. F−L is descriptive, not the matching
  test.
- Done-head ablation: repeat standard test with `world_nodone`; compare F−L,
  F-wins, B/L/F means. No-done is not used for the primary Gate 1 claim.
- Dense evaluation: repeat standard test with dense5 and dense1; report F−L,
  F-wins, B/L/F, actual calls, length, termination. Dense1 is a pilot if
  runtime is prohibitive.

## Gate 1 decision rubric

**H1 (heterogeneity retained).** In the converged standard test, both tasks
show mixed model-level F−L signs: at least 3 of 12 models have positive F−L and
at least 3 of 12 have negative F−L.

**H2 (matching retained).** LF32−Shuffle > 0 on Hopper with a 95% model
bootstrap interval excluding zero, and the Walker point estimate is > 0. The
Walker interval may cross zero; it is a boundary test.

**H3 (termination head does not explain it away).** The no-done ablation does
not eliminate H1 on both tasks, and the done head does not reverse the sign of
the Hopper matching contrast. If done and no-done differ substantially, report
the direction as a mechanism finding without substituting it for H1/H2.

**H4 (dense search does not explain it away).** dense5 does not eliminate H1,
and its Hopper F−L / matching direction is consistent with standard. dense1 is
a pilot check; if runtime limits the pilot to 6 seeds, report it as such and do
not use it to override H1/H2.

**Gate 1 pass (main branch, Phase 2A + 3A):** H1 and H2 hold under the
converged standard protocol, and H3/H4 do not eliminate the phenomenon.

**Gate 1 fail (fallback branch, Phase 2B + 3B):** H1 or H2 fails, or a specific
fix (done head, dense search, Twin-Q, or convergence) demonstrably removes the
sign heterogeneity / matching gain. The report identifies which fix and
quantifies the change; that becomes the diagnostic/repair paper rather than a
broad search-range paper.

No metric or threshold is changed after seeing the Stage 13 test returns. If a
protocol is infeasible (e.g., dense1 runtime), the deviation and reason are
reported; the primary Gate 1 decision uses standard and dense5.

## Reporting

- `STAGE130_P1_RESULTS.md` with H1–H4 tables and raw/processed paths.
- `gate1_summary.json` from `scripts/stage130/gate1_summarize.py`.
- Keep Stage 12.0 frozen numbers separate; never re-use Stage 12.0 models for
  the Stage 13 primary Gate 1 claim.
