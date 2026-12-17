# Stage 12.0 frozen protocol — new-seed independent replication

Frozen 2026-12-16 before any seed 60–83 training return or simulation return was
read. X01 is independent and is not used to change any rule below.

## R05a / freeze checks

- Seeds 60–83; 24 per task, 48 models total. No prior R05 training or 610000+ /
  630000+ / 650000+ evaluation existed at freeze time; Stage 11.8 and 11.9 used
  seeds 46–59 and earlier start ranges.
- R04 independent W′/Q′ is excluded. No K=16, no new threshold, no checkpoint
  selection after seeing returns.
- Inputs and code are SHA-256 recorded in the run directories.

## R05 model fit

One model = IQL actor, matched FQE, DDPM proposal and five-member residual WM.
Classes follow Stage 11.8; IQL/FQE fit uses the training seed (60–83), WM seed
equal to the same seed, DDPM seed equal to the same seed. All training is CPU,
24 concurrent single-core jobs maximum. Models are frozen before evaluation.

## R06 calibration (8 batches × 32 shared starts)

- Walker starts 610000–610255; Hopper 620000–620255.
- Each batch has 32 shared starts and evaluates B, L, F; LF32 chooses between L
  and F on the first 32 starts, one choice per model per batch. M8 chooses
  B/L/F on the first 8 starts. LF12 chooses L/F on the first 12 starts; LF8 is
  the diagnostic first-8 L/F choice; M32 is the high-budget reference.
- Pool8 uses the same M8 first-8 records averaged over all 24 models, with one
  choice per task per batch.
- T is fixed before test: Hopper F, Walker L. T is not a calibration selector.
- Ties follow B, L, F order restricted to the selector's eligible arms.
- All choices and analysis code are written and SHA-256 frozen before R07.

## R07 deployment

- Walker 630000–630127; Hopper 640000–640127; 128 shared starts per task.
- Per model and start, B, L, F and P4 are run once; 24 models ×128 ×4 ×2 =
  24,576 episodes. Every episode starts with the frozen IQL actor for 5–24
  steps, opportunities every 5 steps, at most 16; official termination retained;
  cap 1000.
- No model is removed or added after calibration or interim test returns.
- R08 primary: Hopper LF32 − frequency-preserving ShuffleLF32. Walker is a
  separate boundary. Shuffle preserves each batch's chosen L/F frequency.
- Secondary (per task, 8 comparisons, Bonferroni): M8 − B, L, F, P4, Pool8,
  ShuffleM8, LF12, and NetM8−T. Net = [128 × deployment M8−T + 24 × first-8
  calibration B/L/F mean − first-8 T mean] / 152.
- 20,000 paired bootstrap resamples: 24 models, 8 complete batches and 128
  deployment starts; all arms and selectors share the sampled indices; Pool8
  and shuffle frequencies are recomputed. Master seed 119120. Intervals are
  conditional on the fitted models; no pooling of tasks.
- X01 remains exploratory and does not alter these criteria.
