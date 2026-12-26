# Stage 13.0 Gate 2 pre-registration (holdout 96–107)

2026-12-26, written **before** any holdout evaluation result. Dev seeds 84–89 were used
for discovery/tuning; holdout seeds 96–107 (12 seeds/task) are fresh.

## Frozen method

**Primary candidate: `G0_L + cap2`** — anchor-gated direct Twin-Q (`H=0`) L search:

- candidate set = nearest 4 DDPM proposals **plus** `a_B = π(s)`;
- score `J = min(Q1, Q2)` (Twin-Q FQE, no WM rollout);
- override only if `J(a*) − J(a_B) > 0.10`, `WMspread(a*) ≤ 1.05·WMspread(a_B)`,
  `|Q1−Q2|(a*) ≤ 1.25·|Q1−Q2|(a_B)+1e-4`, `p_done(a*) ≤ p_done(a_B)+1e-5`;
- at most **2 overrides per episode**; otherwise execute `a_B`.

The WM (done head) is used only for the gate/diagnostics, not for the H=0 score.
FQE, actor, WM and DDPM are held fixed; no retraining of the method.

Secondary variants (reported, not primary): `G0_F+cap2`, `G2_L+cap2`, unbounded default
gate. `B` = direct IQL. Standard = stride 5 / 16 opportunities; dense5 = stride 5 /
200; dense1 = stride 1 / 1000. Same 64 test starts (650000–650063) and protocol as
Gate 1.

## Holdout pipeline

- Seeds 96–107, 24 models; fresh IQL 200k, Twin-Q FQE 100k, done WM 30k, DDPM 50k
  (seeds 96–107; see `scripts/stage130/holdout_*.sbatch`).
- `repair_eval.py --seed-base 96 --half 12`; standard/dense5/dense1; 48 shards each
  protocol (`--array=0-95%24`).
- Paired bootstrap over 12 models and 64 starts (20,000 resamples), 95% percentile
  intervals for Δ vs B per task; same resamples for all variants.
- Primary endpoint = mean Δ vs B of `G0_L+cap2`; two tasks; no multiplicity
  correction for the safety gate (explicitly a non-inferiority/safety gate, not a
  superiority test).

## Decision rule

For each task, primary `G0_L+cap2` Δ vs B (`d`, 95% CI `[lo, hi]`):

1. **Standard non-inferiority**: `d ≥ −20` and `lo ≥ −100`.
2. **Dense5 non-inferiority**: `d ≥ −20` and `lo ≥ −100`.
3. **Dense1 no-collapse / non-inferiority**: `d ≥ −50` and `lo ≥ −150`.
4. **No catastrophic task**: dense1 `d ≥ −100`.

- **GATE 2 PASS (safety)** iff (1)–(4) hold on both tasks.
- **GATE 2 STRONG PASS** iff PASS **and** at least one of standard/dense5 task
  contrasts has `lo > 0` (positive gain).
- **GATE 2 PARTIAL** iff dense1 no-collapse (3) holds on both tasks, but
  standard/dense5 non-inferiority fails.
- **GATE 2 FAIL** otherwise (dense1 collapse or catastrophic loss).
- PASS → Phase 3B-2 breadth (HalfCheetah / medium-replay / TD3+BC).
  PARTIAL → Phase 3B-2B safe-monotonic search. FAIL → stop/redesign.

The dev 6-seed result is explicitly **provisional**: all cap2 CIs included 0; no
positive-gain claim is made in advance. Holdout may only confirm/flip the safety gate,
not retroactively change the criteria.
