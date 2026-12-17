# Stage 12.0 paper draft status (corrected)

**Draft:** [PAPER_DRAFT.md](PAPER_DRAFT.md)  
**Phase:** content draft after the crossed-evaluation correction; no venue formatting or page fitting.  
**Venue (provisional):** ECAI 2027; verify current official rules before submission fit.

## What changed

The paper is now titled **Matching Search Range to Offline Controllers Under a Calibration Budget** and follows the corrected crossed analysis:

- Primary LF32−Shuffle: Hopper +203.69 [122.85, 267.05]; Walker2d +56.43 [13.64, 106.69].
- LF32 fixed-reference and calibration-cost analyses added: LF32−T and NetLF32−T.
- M8 secondary table replaced with corrected values; Walker M8−ShuffleM8 +101.34 [18.63, 192.86] passes adjustment; Hopper NetM8−T is +0.92 [-94.04, 112.92].
- X01 uses true LF32 two-way weights: first -5.57 [-33.05, 21.34], later +201.63 [49.98, 310.69].
- X02-A reports the four-batch result and an all-eight-batch sensitivity; X02-B is in Appendix A and FL4 is corrected to 827.4.
- A correction note (§3.4) records the batch-binding/bootstrap and X01-weight fixes. The original draft is in `archive/PAPER_DRAFT_before_correction.md`.

## Contribution type

Empirical/diagnostic study. It is not a method paper and does not claim a general mechanism. The main positive contribution is model-dependent search-range matching; the mechanism evidence localizes the contrast to later decisions but does not identify per-decision causal strength. The deployment result is negative.

## Checks

- Values reconciled with `docs/results/stage120_correction/` (`deployment.csv`, `crossover.csv`, `dose.csv`, `lf32_net_exploratory.csv`, `leave_one.csv`).
- Figure 1 copied from the review: `figures/range_and_cost.png` / `.pdf`.
- M8 negative result, calibration cost, and the post-hoc correction are explicit.
- R03/R04/P0 boundaries retained; Q is not cross-task.
- No new models or simulator runs were performed for this revision.

## Not done

- No ECAI 2027 template or page-limit fitting.
- No BibTeX; reference list is link-based and only partially checked.
- No full-text verification of MOPP/D-MPC/DAS; BCQ/Selectable Headroom/Test-Time Search citations corrected from the review.
- Author, affiliation, and acknowledgement fields absent.
- No reviewer simulation yet.

## Next owner

`ccf-paper-reviewer` for a scoped alignment/claim review, then `ccf-visual-composer` for final figure layout and `ccf-integrity-auditor` / `ccf-submission-checker`.
