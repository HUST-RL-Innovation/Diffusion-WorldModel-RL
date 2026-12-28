# Development follow-up after the matched 9-arm results

Fixed before the three follow-up arms, after inspecting the first batch. Same 5 cells,
same 6 seeds x 64 resets, same stored models. No holdout use. Exploratory only.
Check every first proposal pool and all pre-intervention returns against the original files.
G4 takes the Q-best of the first four unfiltered proposals. It compares with L16, which
chooses the Q-best of the nearest four, and F16, which maximises over 32.
U4 takes the first emitted proposal among the nearest four independently of Q score.
It compares with L16 to check the marginal contribution of ranking within the local set.
Both have 16 scheduled consecutive interventions. All arms generate 32 candidates.
Burst uses the full Q-ranked pool for 8+8 consecutive interventions at offsets 0-7
and 68-75. F16s5 uses offsets 0,5,...,75, so both have the same endpoints and cap.
Compare Burst minus F16s5. This controls the scheduled window, not actual survival,
nor state exposure. If the effect vanishes, do not generalize the F16 vs F16s5 result
to every burst schedule. Report return, termination, length, actual calls and the
same paired bootstrap as the initial batch. Also report G4, U4 and Burst vs B.
