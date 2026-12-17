# P0 protocol — FQE-seed value error across K

Frozen 2026-12-16, before any P0 audit/closed-loop output was inspected.

## Fixed policy and evaluators

- One fixed Hopper IQL actor: seed 52 (Stage 11.8 model).
- One fixed DDPM proposal and five-member WM: seed 52.
- Five independently trained FQE evaluators for that same actor, fit seeds
  13000–13004 (30,000 updates each). Only the FQE training seed changes.
- No new IQL, DDPM or WM; no seeds 60–83; no simulator return was read during
  FQE training or candidate-pool construction.

## Candidate protocol

- Candidate pool: 32 DDPM actions generated from the fixed proposal, with
  per-reset/time noise. K is either the K nearest actions to the IQL action
  (`nearest`, primary) or the first K actions (`prefix`, secondary pure-count
  check), for K = 4, 8, 16, 32.
- WM score: two-step learned WM with the fixed actor as continuation and the
  selected FQE as terminal value; disagreement penalty 1; gamma 0.99.
- Direct value: the selected FQE applied to `(s, a)`.

## Audit

- 32 IQL-visited Hopper states from resets 603000 onward, two fixed candidate
  pools per state (64 pools): each branch starts at the saved pre-decision
  state, executes the candidate, then IQL for the remaining steps to 80;
  return is discounted at 0.99.
- For every pool, evaluator, mode and K, record: selected index, selected true
  branch return, oracle true return among the K candidates, selection regret
  (`oracle - selected`), selected direct-Q, selected WM score, and bias against
  the true branch return.
- Selection agreement across the five evaluators is reported as the mean
  pairwise agreement over the 10 evaluator pairs and the fraction of pools
  where all five agree.
- Primary comparison: nearest-K. Prefix-K is secondary and reported separately.

## Closed loop

- 16 fresh resets (604000–604015), K=4,8,16,32, each of the five FQEs.
- At each opportunity the fixed proposal generates 32 actions; the evaluator
  scores them with the two-step WM; the best among the K nearest to the IQL
  action is executed. IQL controls all other steps; official early termination
  is retained; cap 1000.
- Report full-episode undiscounted return, length, terminated rate, truncated
  rate and calls. No early/late or trust manipulation.

## Reading rule

If K increases while evaluator disagreement, selection regret and closed-loop
loss increase together, the value-estimation-error mechanism is supported. If
these do not move together, the mechanism is not established by this protocol.
The audit is descriptive; it does not by itself establish causality for the
Stage 11.9 role effects.
