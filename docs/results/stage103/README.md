# Stage10.3 corrected Lunar counterfactual audit

Supersedes the invalid Stage8.4 Lunar branch script.

Stage8.4 wrote the normalized 8-D observation into `env.unwrapped.state`; this
attribute is not the Box2D physical state and the step function ignored it.  The
old Lunar oracle/pred-oracle numbers are therefore invalid.

## Correct protocol

- Record `(reset_seed, action_prefix, observation)` when a state is visited.
- Every candidate branch starts from a fresh `reset(seed)` and replays the exact
  action prefix.
- Verify replay reproduces the original observation before scoring.
- Then step the candidate action; continue with frozen SAC for 80 steps.
- true2+Q uses the same terminal SAC Q.

Observed replay error: `max_verify = 0.0` for all 3 seeds.

## Results (3 seeds, 36 states/group, K=32 diffusion candidates)

| group | pred long gain | true2+Q long gain | oracle long gain | pred-oracle agree |
|---|---:|---:|---:|---:|
| SAC visited | -0.419 | +0.296 | +2.158 | 2.8% |
| planner visited | -0.093 | +0.356 | +1.812 | 4.6% |

## Interpretation

- Corrected oracle gain is smaller than the invalid Stage8.4 numbers (+1.8~2.2
  instead of +4.5~7.2), but still positive and much larger than the selected
  action gain.
- true2+Q is positive but does not approach oracle; predicted selection is near
  zero/negative.
- pred-oracle agreement is near chance (1/32 = 3.1%).
- This supports the "candidate pool has improvement, scoring selects poorly"
  claim on Lunar with a physically valid branch protocol.
- It does not by itself establish closed-loop candidate-scaling; the closed-loop
  Lunar evidence remains the Stage9.8 nested/trust study.
