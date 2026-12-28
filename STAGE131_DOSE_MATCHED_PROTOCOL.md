# Stage 13.1 matched intervention test (development only)

Fixed before launching the new measurements on 2026-12-28. Base revision cfee6cb.
No training, no tuning and no holdout seeds. All returns use Gymnasium v5, 1000-step cap.
Five cells at 200k training steps on medium: Hopper and Walker2d IQL/TD3+BC, HalfCheetah IQL.
Use seeds 84-89, starts 650000-650063 and the original per-reset start time 5..24.
Use the existing 5-member non-RPF FQE ensemble and 32 DDPM candidates with the same
per-time-step noise as baseline_eval.py. No WM scoring, cooldown or threshold tuning.
After scheduled opportunities, follow the frozen actor. Do not condition on survival.

* B follows the actor. F picks the highest mean Q, R picks the first unranked draw,
  L picks the highest Q among the four closest proposals, A adds the actor to F with ties going to the actor.
* Arms B, F1, R1, L1, F16, F16s5, R16, L16 and A16. The number is the opportunity cap,
  consecutive unless suffixed s5 (stride five). A16 can decline to act. Include all episodes,
  even if no scheduled opportunity was reached.
* Primary descriptive tests per cell: F1 minus B, F16 minus F1, A16 minus F16 and A16 minus B.
  Secondary: F16 minus F16s5 (spacing and window both change), F1 minus R1,
  F16 minus R16, L1 minus F1 and L16 minus F16. Record termination, length,
  calls and executed actions. Conditional first-step predicted Q gains are compared
  with discounted reward differences for single-action arms only (gamma 0.99).
* Match seed/reset, bootstrap the models and the shared resets separately with replacement
  20,000 times, RNG 119120, percentile 95% intervals. No pooled episodes as independent models.
  Exploratory contrasts without multiplicity adjustment. Report nulls, downside and task differences.
* Integrity gates: complete 6x64 grid per cell, identical pre-intervention return, same first
  proposal set, F1/16 first-action match, actor returns match existing dev records.
  A16 beating F16 without beating B is mitigation, not evidence of a better policy.
  Cross-task contrasts do not isolate the causal role of termination.
