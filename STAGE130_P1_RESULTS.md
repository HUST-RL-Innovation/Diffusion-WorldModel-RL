# Stage 13.0 Phase 1 / Gate 1 results

2026-12-18 · seeds 84–95 · 24 models · 200k IQL / 100k Twin-Q FQE / 30k WM done / 50k DDPM

## Verdict

**Gate 1 FAILS under the pre-registered rubric. Enter Phase 2B (root-cause ablation).**

The Stage 12.0 model-dependent full-vs-local preference did **not** replicate after convergence, Twin-Q FQE, the WM termination head, and the done-head WM:

- **H1 fails**: Hopper has **0/12** models with F−L > 0 (needs ≥3 positive and ≥3 negative); Walker has 4/12 positive.
- **H2 fails**: Hopper LF32−Shuffle = **0.0** (all 12 calibrations choose L); Walker matching is +45.69 [0.00, 96.35], but H2 requires Hopper positive with interval excluding zero.
- **H3**: no-done does not eliminate H1; done head improves F but does not restore heterogeneity (Walker F-wins 4 done vs 1 no-done; Hopper 0 vs 0).
- **H4**: dense5 does not eliminate H1 and makes F worse, so the loss of heterogeneity is not caused by the sparse 16-opportunity protocol.

The mechanism changed: with converged controllers, **B (direct IQL) is the best arm on both tasks**, and F is clearly harmful. The Stage 12.0 F-benefit heterogeneity appears to be coupled to the under-trained 12k-step IQL and/or the original single-Q FQE; the 12k and single-Q ablations are running to separate those causes.

## 1. P1-1 converged standard evaluation (done WM)

Standard: stride 5, 16 opportunities; 32 calibration starts (660000–660031); 64 test starts (650000–650063); 12 seeds/task; 20k model bootstrap.

| Metric | Hopper | Walker2d |
|---|---:|---:|
| F-wins (of 12) | **0 / 12** | **4 / 12** |
| F−L mean [95% CI] | **−1107.03 [−1388.74, −821.39]** | **−163.35 [−334.31, −31.51]** |
| B return | **2989.64** | **6072.91** |
| L return | 2858.16 | 6063.29 |
| F return | 1751.13 | 5899.93 |
| LF32 choices choosing F | 0 / 12 | 3 / 12 |
| LF32−ShuffleLF32 [95% CI] | 0.00 [0.00, 0.00] | +45.69 [0.00, 96.35] |

- Converged IQL is much stronger than Stage 12.0: B rises from 861.9 → 2989.6 (Hopper) and 2100.1 → 6072.9 (Walker).
- Full search F is now the worst arm on both tasks; Hopper F falls to 1751.1. The Stage 12.0 Hopper F-benefit (15/24 positive) is gone (0/12).
- Walker retains some mixed signs (4/12 positive) and a positive LF32−Shuffle point estimate, but the Hopper gate fails.
- 200k H1/H2 fail; compare 12k IQL ablation (`16036` / `16037`) for training-step attribution.

## 2. P1-2 termination-head ablation (done vs no-done)

Same 200k IQL, Twin-Q FQE and DDPM; WM only differs in `predict_done`.

| Task | F-wins done | F-wins no-done | F−L done | F−L no-done | F return done / no-done | L return done / no-done |
|---|---:|---:|---:|---:|---:|---:|
| Hopper | 0/12 | 0/12 | −1107.03 | −1160.64 | 1751.1 / 1683.0 | 2858.2 / 2843.7 |
| Walker2d | **4/12** | 1/12 | −163.35 | −194.66 | 5899.9 / 5893.0 | 6063.3 / 6087.6 |

- The done head **reduces the harm of F** (F return +68 Hopper, +7 Walker; Walker F-wins 4 vs 1) but does not restore Hopper heterogeneity or make F competitive.
- This is consistent with P0-1: termination hazard is part of Hopper F harm, but not the only cause after convergence.
- Done head is not the cause of Gate 1 failure; no-done also fails H1/H2.

## 3. P1-3 dense search

Standard vs dense5 (stride 5, no 16-opportunity cap) with done WM:

| Task | F−L standard | F−L dense5 | F standard / dense5 | L standard / dense5 | calls standard / dense5 | length standard / dense5 |
|---|---:|---:|---:|---:|---:|---:|
| Hopper | −1107.03 | **−1372.52** | 1751.1 / 1158.7 | 2858.2 / 2531.2 | 16.0 / 59.3 | 467.6 / 309.7 |
| Walker2d | −163.35 | **−374.57** | 5899.9 / 5702.0 | 6063.3 / 6076.6 | 15.6 / 190.2 | 970.3 / 963.7 |

- Dense search does **not** rescue F; it makes F−L more negative. The sparse protocol is not the source of the Stage 12.0 heterogeneity.
- Hopper dense5 has mean 59.3 calls and 309.7 length because dense full search causes early termination.
- dense1 6-seed pilot (seeds 84–89; 48 shards) is also complete and more extreme:
  - Walker: F−L standard −132.1 → dense1 **−5241.8**; F-wins 2/6 → 0/6; F return 5917 → 547; L 6049 → 5789; calls 15.7 → 144.5; length 975 → 160.
  - Hopper: F−L standard −1287.4 → dense1 −818.4; F-wins 0/6 → 0/6; F 1774 → 499; L 3062 → 1317; calls 16.0 → 143.6; length 475 → 159.
  - Dense1 therefore also fails H1/H4 and strongly degrades both F and L; dense5 is sufficient for H4.

## 4. Gate 1 decision

Per the pre-registered protocol:

- H1 **fail** (Hopper 0/12 positive; mixed-sign requirement fails).
- H2 **fail** (Hopper LF32−Shuffle 0, interval contains 0).
- H3/H4 do not remove the failure; done head partially helps F, dense5 worsens F.
- **Gate 1 → Phase 2B** (root-cause diagnosis/repair), not Phase 2A (breadth expansion).

This is a substantive finding, not a null: convergence and/or Twin-Q FQE changed the phenomenon, and the Stage 12.0 F-benefit heterogeneity was tied to the earlier 12k/single-Q setup. The fallback branch is now the main line.

## 5. Phase 2B ablations in progress

| Ablation | What changes | What it isolates | Jobs |
|---|---|---|---:|
| 12k IQL + same Twin-Q/done WM/DDPM | IQL 12k instead of 200k | training steps | `16036` (IQL), `16037` (FQE) |
| single-Q FQE + same 200k IQL/done WM/DDPM | legacy one-critic FQE | Twin-Q | `16038` |
| done vs no-done | WM done head | termination head | already run |
| dense vs standard | search protocol | sparse protocol | already run |

12k IQL uses the same seeds 84–95 and the same data; Twin-Q FQE, done WM, DDPM and evaluation protocol are matched to the 200k condition. Single-Q FQE uses the same 200k actors; world/diff are shared. Standard calibration/test will be run for both ablations.

**Phase 2B result (2026-12-18 08:15):** the 12k ablation restores mixed signs and positive
matching (Hopper 6/12 F-wins, LF32−Shuffle +128.59 [45.09, 192.91]; Walker 3/12,
+157.18 [0.00, 287.20]); single-Q at 200k still fails H1 (Hopper 1/12, Walker 2/12,
matching +144.77 [0.00, 381.33] / −6.88 [−39.68, 22.31]). **Training steps are the primary
cause; Twin-Q, done head and sparse search are not.** Details in
[STAGE130_P2B_RESULTS.md](STAGE130_P2B_RESULTS.md).

Status at 2026-12-18 08:15: all Phase 1 and Phase 2B jobs complete; Gate 1 remains
FAIL under the pre-registered rubric; Phase 2B/3B diagnostic branch is the next line.

## 6. Files

```text
STAGE130_P1_RESULTS.md
STAGE130_GATE1_PROTOCOL.md
runs/stage130_eval/summary/gate1_summary.json
runs/stage130_eval/summary/test_standard_done_models.csv
runs/stage130_eval/{test_standard_done,test_standard_nodone,cal_standard_done,test_dense5_done,test_dense1_done}
checkpoints/stage130/{iql,fqe,world_done,world_nodone,diff}_*
scripts/stage130/gate1_eval.py, gate1_summarize.py
```

Stage 12.0 frozen results and the paper are unchanged; Stage 13.0 is a separate
artifact check and fallback branch.
