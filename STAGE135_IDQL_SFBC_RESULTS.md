# Stage 13.5 Task 2 — correct IDQL / SfBC Holdout baselines

2026-12-30 · zero-retraining test-time baselines on IQL Holdout seeds 96–107
(Hopper, Walker, HalfCheetah IQL cells) · 32-sample DDPM pool · 16 takeover
steps (start 5–24) · 64 starts/model · paired two-level bootstrap, 20,000 ·
same start/noise seeds as Stage 13.3 Step 1.1.

## Audit correction: the old F16_iqlQ arm was invalid

`rats_eval.Store` calls `load_actor`, which only loaded `checkpoint["actor"]`
and left IQL `q1/q2/v` randomly initialized. Therefore `F16_iqlQ` in Stage 13.3
Step 1.1 and in the Stage 13.4 CQL tables was scoring with **random twin-Q**
weights. Stage 13.5 loads the full IQL checkpoint (`q1, q2, v, actor`) for IDQL
and corrects `load_actor` itself. The old F16_iqlQ rows are withdrawn.

| Cell | old F16_iqlQ (random Q) | new IDQL_greedy_N32 (full IQL) |
|---|---:|---:|
| Hopper | 2364.3 (Δ−473.2) | 2120.7 (Δ−716.8) |
| Walker | 3549.8 (Δ−2489.9) | 4791.7 (Δ−1248.0) |
| HalfCheetah | 4907.4 (Δ−135.1) | 5034.4 (Δ−8.1) |

The qualitative conclusion that greedy twin-Q collapses on Hopper/Walker
remains, but the Walker magnitude was exaggerated by the random-Q bug; the
HalfCheetah IQL-Q penalty was essentially an artifact.

## Results (Δ vs B; 12 models ×64 starts = 768 pairs/cell)

### Hopper (B = 2837.5)

| Arm | Mean | Δ vs B [95% CI] | Wins |
|---|---:|---:|---:|
| R16 | 2860.7 | +23.2 [−57.1, 106.5] | 9/12 |
| IDQL_exp70_N32 | 2866.8 | +29.3 [−60.9, 123.6] | 7/12 |
| IDQL_exp90_N32 | 2848.1 | +10.6 [−79.2, 102.1] | 4/12 |
| IDQL_exp70_N4 | 2890.1 | +52.6 [−44.5, 154.2] | 8/12 |
| IDQL_greedy_N4 | 2828.1 | −9.4 [−112.0, 88.0] | 5/12 |
| IDQL_greedy_N32 | 2120.7 | **−716.8 [−1053.0, −403.7]** | 0/12 |
| SfBC_b0.5 | 2804.1 | −33.4 [−140.1, 73.0] | 5/12 |
| SfBC_b2.0 | 2431.2 | **−406.3 [−708.8, −146.7]** | 1/12 |
| SfBC_b5.0 | 2132.5 | **−705.0 [−1091.5, −374.1]** | 0/12 |
| F16_mean (ref) | 2118.0 | −719.5 [−1130.1, −369.0] | 1/12 |

IDQL expectile N32/N4 is safe/neutral on Hopper (all CIs cross zero) and
substantially improves over greedy N32. SfBC is temperature-sensitive: β=0.5
is neutral, β=2/5 collapse like mean-argmax.

### Walker (B = 6039.7)

| Arm | Mean | Δ vs B [95% CI] | Wins |
|---|---:|---:|---:|
| R16 | 5217.3 | **−822.4 [−1186.7, −509.7]** | 0/12 |
| IDQL_exp70_N32 | 5396.4 | **−643.3 [−927.5, −395.3]** | 0/12 |
| IDQL_exp90_N32 | 5669.1 | **−370.6 [−618.2, −184.6]** | 0/12 |
| IDQL_exp70_N4 | 5398.2 | **−641.4 [−966.6, −376.8]** | 0/12 |
| IDQL_greedy_N4 | 5621.4 | **−418.3 [−660.3, −222.4]** | 0/12 |
| IDQL_greedy_N32 | 4791.7 | **−1248.0 [−1748.3, −789.0]** | 0/12 |
| SfBC_b0.5 | 5624.0 | **−415.7 [−606.5, −246.1]** | 0/12 |
| SfBC_b2.0 | 5319.0 | **−720.7 [−1100.0, −411.9]** | 0/12 |
| SfBC_b5.0 | 4981.7 | **−1058.0 [−1442.6, −693.6]** | 0/12 |
| F16_mean (ref) | 4882.6 | −1157.0 [−1658.4, −716.9] | 0/12 |

No arm reaches B on Walker. IDQL expectile/N4 reduces collapse relative to
greedy N32 and R16, but every arm remains significantly negative. The best
IDQL arm (expectile τ=.9, N32) is −370.6, still far from safe.

### HalfCheetah (B = 5042.5)

| Arm | Mean | Δ vs B [95% CI] | Wins |
|---|---:|---:|---:|
| R16 | 4943.0 | **−99.5 [−155.5, −60.6]** | 0/12 |
| IDQL_exp70_N32 | 4950.5 | **−92.0 [−153.2, −47.6]** | 0/12 |
| IDQL_exp90_N32 | 4981.4 | **−61.1 [−104.8, −28.4]** | 0/12 |
| IDQL_exp70_N4 | 4931.8 | **−110.7 [−174.2, −64.9]** | 0/12 |
| IDQL_greedy_N4 | 5019.9 | −22.7 [−84.9, 19.1] | 4/12 |
| IDQL_greedy_N32 | 5034.4 | −8.1 [−44.1, 18.7] | 3/12 |
| SfBC_b0.5 | 4989.7 | **−52.8 [−93.1, −21.0]** | 1/12 |
| SfBC_b2.0 | 5032.3 | −10.2 [−38.9, 18.7] | 2/12 |
| SfBC_b5.0 | 5051.4 | +8.9 [−16.7, 32.7] | 6/12 |
| F16_mean (ref) | 5054.6 | +12.1 [−18.2, 40.5] | 7/12 |

On HalfCheetah there is no catastrophic failure for these baselines; greedy
N4/N32 and SfBC β=2/5 are approximately neutral, while IDQL expectile and
low-temperature SfBC pay a small (≤110-point) cost.

## Reading

- **IDQL expectile works as a safety valve, not a free improvement**: it avoids
  the catastrophic greedy-N32 collapse on Hopper (and partially on Walker), but
  does not beat B on Walker. Increasing N from 4 to 32 under greedy selection
  hurts; under expectile weighting the N4/N32 difference is small on Hopper and
  Walker (τ=.7 arms nearly identical).
- **SfBC's Boltzmann temperature is a selection-pressure dial**: low β is safe,
  high β reproduces mean-argmax collapse on Hopper/Walker.
- **No tested test-time baseline beats B on Walker**; this reinforces the
  paper's structural conclusion rather than offering a new method.
- Old F16_iqlQ numbers are retracted; the corrected full-IQL greedy result is
  still significantly negative on Hopper/Walker, so the broad “IQL-Q alone is
  insufficient” conclusion stands, with corrected magnitudes.

## Files

```text
STAGE135_IDQL_SFBC_RESULTS.md
scripts/stage130/idql_sfbc_holdout.py
scripts/stage130/idql_sfbc_holdout.sbatch
scripts/stage130/idql_sfbc_summary.py
docs/results/stage135_idql_sfbc/idql_sfbc_holdout.csv
runs/stage135_idql_sfbc/raw/...
```
