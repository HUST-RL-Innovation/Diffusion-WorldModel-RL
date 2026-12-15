# Stage 11.4 Walker2d-v4 paired intervention protocol (2026-12-12)

Frozen model seeds 43, 44 and 45, FQE weights at update 30000 from Stage 11.3.
Use reset seeds 260000 through 260095, common to all modes and models. Smoke tests use other resets.
For each reset choose one start index 5 through 24 (zero-based) from a separate fixed RNG.
Follow deterministic IQL up to this point. Replace its action once or every 80, 20 or 5 steps from the same index until the environment ends. All other steps use deterministic IQL. Include uninterrupted IQL as a control. Keep all resets even if termination occurs before the first replacement.
Methods use 32 frozen diffusion samples with the same per-model, reset and step random stream. After trajectories diverge, samples are conditioned on the current state of the respective method.
Compare original two-step planner, direct FQE, uniform random, nearest to IQL, highest FQE among four nearest, and uniform among four nearest. The last pair tests whether local ranking beats the restriction alone. Never read a simulator return at selection time.

Primary outcome is raw full episode return. The four primary contrasts compare direct FQE to IQL and to the original planner at each of once and every 80 steps. Use 20,000 paired reset-block bootstrap draws with frozen model seeds equally weighted. Report 95% intervals and 98.75% Bonferroni percentile intervals for these four contrasts. Require positive lower bounds against both controls at a given schedule to claim a benefit. All other contrasts and seed breakdowns are exploratory. Do not pick the highest empirical score and promote it to a primary contrast.
Diagnostic windows use the initial replacement and 79 following steps with discount 0.99, stopping at environment end. The once and every-80 schedules must match exactly in this window. Check for common reset prefixes, noise seeds, first action selection and interventions. Measure raw returns, realized rates, episode lengths, first action distances, predicted advantage and observed losses. No new fitting, tuning on this set or cross-task claims.
