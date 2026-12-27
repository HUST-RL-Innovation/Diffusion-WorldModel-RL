# Stage 13.1 critical necessity controls E1–E6 (pre-registered)

2026-12-27, written before E1–E6 evaluation. Dev seeds 84–89; existing models; no
retraining. Cluster rule: max 4 tasks per node (`--nodelist` + `%4`).

## Questions and predictions

- **E1 (HC 200k dense1)**: RATSB2 vs **TR-only 16** (anchor + 16 local Gaussian
  candidates; no DDPM). If TR16 ≈ RATSB2, the +125 HC dense1 gain is mainly local
  search; if RATSB2 > TR16, DDPM contributes beyond local search.
- **E2 (HC 200k dense1)**: RATSB2 (16 local +16 DDPM, total 32 non-anchor) vs
  **TR-only 32** (32 local, same non-anchor count). Tests DDPM at equal candidate
  count.
- **E3 (HC 200k dense1)**: RATSB2 (DDPM budget 2) vs **Unlimited** (budget 10^6).
  Tests whether the global budget is necessary for HC dense1.
- **E4 (Hopper)**: 12k/200k × standard/dense1 RATSB2; separates policy training
  degree from search density. 12k dense1 is new; other three from earlier runs.
- **E5 (Hopper 200k dense1)**: when DDPM budget is exhausted, fallback to anchor
  (existing RATSB2) vs **re-select the best safe local-TR action**. Tests whether the
  budget benefit is budget control or conservative fallback.
- **E6 (Walker 200k dense1)**: repeat E1/E2/E3 core contrasts on Walker:
  RATSB2, TR16, TR32, Unlimited.

## Frozen settings

- FQE: existing 5-member ensembles; β=0.6; cooldown 5; WM filter; τ/ki same as
  RATSB2; no task-specific changes.
- HC candidate count: RATSB2 = anchor +16 local +16 DDPM =33; TR16 = anchor+16=17;
  TR32 = anchor+32=33.
- Standard=16 opportunities; dense5=200; dense1=1000; 64 starts; 6 models/task;
  paired bootstrap 20,000.
- All E1–E6 are dev/diagnostic, not new holdout; results are not for a fresh
  confirmatory claim. No post-hoc change of β.

## Decision reading (no forced pass/fail)

- If TR16/TR32 match RATSB2 on HC dense1 → the HC positive result is a local-search
  effect; downgrade "DDPM necessity" language.
- If Unlimited > RATSB2 on HC dense1 → budget costs some HC gain; report tradeoff.
- If budget-exhausted local fallback > anchor fallback → budget benefit partly
  comes from fallback selection; do not attribute all to global authority.
- If Walker shows the same ordering as Hopper → termination-amplification mechanism
  generalizes; if not, report boundary.
