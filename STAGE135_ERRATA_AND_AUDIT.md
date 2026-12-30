# Stage 13.5 audit — two implementation bugs and retracted results

2026-12-30 · branch `stage13.5-cql-fix` · written before final Stage 13.5 CQL
and AntMaze gate outcomes were complete; numerical results live in the
companion reports. This file records what was wrong in Stage 13.4 and which
old numbers must not be cited.

## Bug A — CQL penalty in raw Q space and unbounded upward push

`scripts/stage130/train_fqe_ensemble.py` (Stage 13.4) computed the TD loss in
`scaled_q` space (`reward_scale=0.1`) but computed the CQL penalty with
`critic.q_all()` (`raw Q = scaled_q / 0.1`), and used only uniform random
actions in the logsumexp:

```python
# old (invalid)
q_rand = critic.q_all(obs_rep, rand_actions)   # raw Q, 10x scaled
q_data = critic.q_all(obs, actions)            # raw Q
cql_pen = (torch.logsumexp(q_rand, dim=1) - q_data).mean()
loss = loss + cql_alpha * cql_pen
```

Consequences:

1. The CQL gradient on `scaled_q` was 10× larger than intended (100× relative to
   the scaled MSE), so α=0.1 acted like a much larger penalty.
2. With no `q_data` or policy action in the logsumexp, `q_data` had a constant
   negative penalty gradient (`-1` per member), i.e. it was pushed **up**
   without bound whenever `q_rand < q_data`; this is opposite to CQL's
   conservative lower-bound direction.
3. Empirically, old `stage134_cql` checkpoints had 2×–70× inflated raw
   `val_q_mean` and `val_td_rmse` of 45–2208 (versus plain ~0.6) across Hopper,
   Walker and HalfCheetah; the old CQL tradeoff/dense1 results are therefore
   **implementation artifacts, not standard CQL tradeoffs**.

### Fix (Stage 13.5)

- All CQL terms are computed in `scaled_q_all` space.
- `--cql-mode margin` (non-negative): `logsumexp([q_rand, q_data]) - q_data`
  per member — `q_data` is inside the logsumexp, so its upward gradient
  vanishes once `q_rand < q_data`.
- `--cql-mode cql_h`: scaled CQL(H) with uniform random + noisy data-policy
  actions and `logsumexp(concat) - log(2K) - q_data`.
- Added fixed random-action validation diagnostics `val_q_rand_mean` and
  `ood_gap = val_q_mean - val_q_rand_mean`, plus `cql_mode` in the payload.
- **Retraction:** all Stage 13.4 `stage134_cql*` scalar results, including the
  claimed “CQL destroys HalfCheetah dense1 +937.5 → −2307.7” and “Hopper
  Holdout CQL−plain +769.9” numbers, are withdrawn. They are evidence about a
  buggy implementation only. New results are under `stage135_cql*`.

## Bug B — IQL `F16_iqlQ` used randomly initialized Q/V heads

`scripts/stage130/train_fqe_twin.py:load_actor` loaded only
`checkpoint["actor"]` into a fresh `IQLAgent`. `rats_eval.Store` used that
agent for `F16_iqlQ`, so Stage 13.3 Step 1.1 and Stage 13.4 CQL Holdout
`F16_iqlQ` scored candidates with **random twin-Q weights** (not the trained
IQL critic). The random-Q arm produced large apparent Walker collapse
(−2489.9 relative to B) and a spurious HalfCheetah penalty.

### Fix (Stage 13.5)

- `load_actor` now loads `q1`, `q2`, `v` when present for IQL checkpoints.
- `idql_sfbc_holdout.py` loads the full IQL checkpoint explicitly for IDQL.
- Corrected full-IQL greedy N32 results: Hopper 2120.7 (Δ−716.8), Walker
  4791.7 (Δ−1248.0), HalfCheetah 5034.4 (Δ−8.1). The qualitative conclusion
  that greedy twin-Q collapses on Hopper/Walker remains; the Walker −2490
  magnitude and HC −135 IQL-Q penalty were artifacts.
- **Retraction:** old `F16_iqlQ` rows in Stage 13.3/13.4 tables are withdrawn;
  use `STAGE135_IDQL_SFBC_RESULTS.md` and the new `IDQL_greedy_N32` arm.

## Bug C (carried from Stage 13.4) — AntMaze dataset split and IQL omissions

Stage 13.4's AntMaze preparation split at every `terminals|timeouts` event and
reported wrong trajectory counts; IQL also missed the Kostrikov AntMaze
reward shift (`r - 1`) and Gaussian actor. Stage 13.5 corrects all three in
`prepare_antmaze_dataset.py`, `scripts/stage76_train_iql.py` (`--reward-shift`,
`--gaussian-actor`) and `models/stage76/iql.py`, then runs the strict one-shot
gate with the validated `antmaze_d4rl_env.py`.

## What remains valid from Stage 13.3/13.4

- Stage 13.2/13.3 causal and dense1 results that do not depend on
  `F16_iqlQ` (all FQE-based arms, B/R16, A16, G4/L16, Burst) remain valid.
- The AntMaze environment-compatibility diagnosis and D4RL adapter validation
  in Stage 13.4 remain valid; the old Stage 13.4 AntMaze IQL 0%/62.5% result
  is superseded by the Stage 13.5 one-shot gate.
