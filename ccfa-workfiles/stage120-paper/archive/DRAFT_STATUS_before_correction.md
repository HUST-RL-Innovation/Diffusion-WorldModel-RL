# Stage 12.0 paper draft status

**Draft:** [PAPER_DRAFT.md](PAPER_DRAFT.md)  
**Phase:** content draft; no venue formatting or page fitting.  
**Venue (provisional):** ECAI 2027; verify current official rules before submission fit.

## What changed from the earlier draft

The earlier draft centered on the Pendulum/Lunar/Walker candidate-scaling audit.
The Stage 12.0 draft is reorganized around the new-seed replication and the
mechanism evidence:

- C1: new-seed LF32 vs Shuffle replication (R05–R08);
- C3: first/later crossover (X01, X02-A) and later-search dose (X02-B);
- C2: low-budget M8 deployment result (negative);
- boundaries: R03 roles, R04 W′/Q′, P0, and the old candidate-scaling context.

The old draft is preserved separately and should not be used as the main
manuscript.

## Structure and tables

1. Introduction
2. Related Work
3. Setting and Protocol
4. Model-Dependent Search Range Replicates
5. Where Does the Benefit Come From?
6. Low-Budget Deployment Value Is Not Established
7. Component Probes and Negative Results
8. Discussion and Limitations
9. Conclusion

Four tables: primary LF32–Shuffle, first/later decomposition, dose, and M8
secondary; component probes are kept in prose.

## Claims frozen

[C1–C5 claim/evidence matrix](../stage120-claim-freeze/CLAIM_EVIDENCE_MATRIX.md).

- C1 passes: Hopper +201.79 [118.73, 267.96], Walker +60.22 [7.36, 118.99].
- C2 fails: M8 does not beat fixed F, Pool8, LF12, or net.
- C3: later search is the robust mechanism; first and spacing are not.
- C4: Q is Hopper-only; W′/Q′ fails; P0 does not synchronize.
- No method claim.

## Checks performed

- Numbers reconciled against R05–R08, X01, X02-A, X02-B and the earlier R03/R04/P0 reports.
- `M8` negative result is stated in abstract, results, and conclusion.
- `Q` is not presented as cross-task.
- X02-A uses 64 deployment starts; X02-B is old-model only.
- No new experiments were run for this draft.
- Old candidate-scaling results are context, not the main claim.

## Not done

- No ECAI 2027 template or page-limit fitting.
- No figures rendered; tables only.
- No BibTeX file; reference list is link-based.
- Full-text verification of MOPP/D-MPC/DAS and citation details is still needed.
- Author and acknowledgement fields absent.
- No reviewer simulation yet.

## Next owner

`ccf-paper-reviewer` for a scoped alignment/claim review, then
`ccf-visual-composer` for the two main figures (range matching and first/later
decomposition), then `ccf-integrity-auditor` and `ccf-submission-checker`.
