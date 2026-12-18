# Stage 13.0 Phase 2B — root-cause ablation after Gate 1 failure

2026-12-18 · seeds 84–95 · 24 models · standard protocol (stride 5, 16 opportunities)

## Verdict

**The Stage 12.0 full-vs-local preference is primarily an under-training artifact of the 12k-step IQL actor.** With 12k IQL and the same Stage 13.0 Twin-Q FQE, done-head WM and 50k DDPM, mixed F−L signs and positive LF32−Shuffle matching reappear. At 200k IQL, the heterogeneity is lost (Hopper 0/12 F-wins; matching 0) and B becomes the best arm. Twin-Q FQE is not the primary cause: single-Q FQE at 200k still fails H1 (Hopper 1/12, Walker 2/12). Termination head helps F somewhat but does not restore heterogeneity; dense search makes F worse.

## Ablation table (all standard protocol; done WM unless noted)

| Condition | IQL steps | FQE | Hopper F-wins | Hopper F−L | Hopper LF32−Shuffle [95% CI] | Walker F-wins | Walker F−L | Walker LF32−Shuffle [95% CI] |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Gate1 main | 200k | Twin-Q | **0/12** | −1107.0 | **0.00 [0.00, 0.00]** | **4/12** | −163.4 | +45.69 [0.00, 96.35] |
| Convergence ablation | **12k** | Twin-Q | **6/12** | **+59.2** | **+128.59 [45.09, 192.91]** | **3/12** | −377.8 | **+157.18 [0.00, 287.20]** |
| FQE ablation | 200k | **single-Q** | **1/12** | −1212.1 | +144.77 [0.00, 381.33] | **2/12** | −329.5 | −6.88 [−39.68, 22.31] |

- **12k convergence ablation**: H1 passes on both tasks (Hopper 6 positive/6 negative; Walker 3 positive/9 negative); H2 passes (Hopper matching CI excludes zero; Walker point positive). The 12k condition uses the same new seeds, Twin-Q FQE, done WM, DDPM and evaluation; only IQL steps change from 200k to 12k.
- **Single-Q ablation**: H1 fails on both tasks; Hopper matching is positive but only 1/12 models chooses F; Walker matching is negative. Twin-Q is therefore not the cause of the Gate 1 failure.
- **Done vs no-done** (200k): done head improves F return (+68 Hopper, +7 Walker) and Walker F-wins (4 vs 1) but leaves H1 failing; termination hazard is secondary, not the primary cause.
- **Dense5 vs standard** (200k): F−L becomes more negative; dense1 pilot also fails (F-wins 0/6 on both tasks; severe degradation). Sparse search is not the cause.

## What this means

1. **Under-training is the active ingredient.** The 12k IQL actor has B ≈ 898/2270 (Hopper/Walker); the 200k actor reaches B ≈ 2990/6073. At 12k, F helps on 6/12 Hopper and 3/12 Walker models and matching is positive; at 200k, F is worse than L and B on average, Hopper heterogeneity vanishes.
2. **This is a negative result for the Stage 12.0 phenomenon as an intrinsic property of converged controllers.** The model-dependent range preference in Stage 12.0 was coupled to the under-trained 12k controller (and partially to the earlier FQE/WM setup), not a robust property of converged offline RL.
3. **Twin-Q FQE is not a rescue or cause.** It changes magnitudes (Hopper −1107 vs single-Q −1212) but not the H1 failure at 200k.
4. **Termination head and dense search are second-order.** Both matter for magnitudes: done reduces F harm; dense increases it. Neither restores the Stage 12.0 heterogeneity.
5. **Next branch: Phase 2B/3B, diagnostic/repair line.** The paper line should not claim a converged model-dependent range preference. The defensible contribution is a **training-step / policy-strength diagnostic**: search-range benefit shrinks and reverses as the offline controller converges; full-pool search becomes harmful; the apparent model-dependent heterogeneity at 12k is an under-training artifact. A repair is simply longer training (and/or an actor-quality-aware decision rule), not a low-budget calibration method.

## Boundary and caveats

- 12k vs 200k are two points; an intermediate-step dose curve (e.g., 25k/50k/100k) is the next diagnostic to locate the transition.
- The 12k condition reuses the Stage 13 WM/DDPM (data-only) but trains 12k IQL and its own Twin-Q FQE; it is not the old Stage 12.0 model set. It is a cleaner step ablation than the old-vs-new comparison.
- The single-Q ablation at 200k uses the same actors/WM/DDPM; only the critic head changes.
- H1/H2 are from the pre-registered Gate 1 rubric; Gate 1 itself remains **FAIL** because the primary 200k condition fails. The 12k result explains the failure; it does not retroactively change Gate 1.
- No Stage 12.0 frozen numbers or paper draft were modified.

## Files

```text
STAGE130_P2B_RESULTS.md
docs/results/stage130_p1/summary_main/gate1_summary.json
docs/results/stage130_p1/summary_12k/gate1_summary.json
docs/results/stage130_p1/summary_singleQ/gate1_summary.json
runs/stage130/logs/{iql12k,fqe12k,fqe_singleq,eval_ablation}_*
scripts/stage130/{iql12k,fqe12k_cpu,fqe_singleq_cpu,eval_ablation}.sbatch
```
