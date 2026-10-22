# Stage6.6 final safe-planner result

Selected from dev: `safe_0.002`

| task | policy | mean | median | tail<-500 | fallback |
|---|---|---:|---:|---:|---:|
| pendulum | planner | -219.5 | -179.2 | 4.7 | 0.000 |
| pendulum | sac | -145.6 | -123.6 | 0.0 | 0.000 |
| pendulum | safe_0.002 | -145.6 | -123.6 | 0.0 | 0.143 |
| pendulum_delay1 | planner | -257.9 | -240.1 | 11.0 | 0.000 |
| pendulum_delay1 | sac | -151.4 | -124.6 | 0.0 | 0.000 |
| pendulum_delay1 | safe_0.002 | -150.8 | -124.0 | 0.0 | 0.170 |
| pendulum_gravity12 | planner | -357.4 | -331.1 | 22.0 | 0.000 |
| pendulum_gravity12 | sac | -169.5 | -124.3 | 0.0 | 0.000 |
| pendulum_gravity12 | safe_0.002 | -169.2 | -124.4 | 0.0 | 0.191 |
| pendulum_length08 | planner | -197.8 | -171.9 | 2.3 | 0.000 |
| pendulum_length08 | sac | -124.8 | -119.5 | 0.0 | 0.000 |
| pendulum_length08 | safe_0.002 | -124.9 | -119.6 | 0.0 | 0.128 |
| pendulum_mass15 | planner | -360.1 | -322.9 | 25.0 | 0.000 |
| pendulum_mass15 | sac | -195.2 | -125.2 | 4.0 | 0.000 |
| pendulum_mass15 | safe_0.002 | -195.3 | -125.3 | 4.0 | 0.201 |
| pendulum_noise005 | planner | -218.2 | -196.6 | 5.0 | 0.000 |
| pendulum_noise005 | sac | -146.2 | -124.1 | 0.0 | 0.000 |
| pendulum_noise005 | safe_0.002 | -146.0 | -123.9 | 0.0 | 0.204 |

Paired deltas (same reset seeds):

| task | comparison | delta | seeds |
|---|---|---:|---|
| pendulum | safe_0.002_minus_planner | +73.9 | 74.8;83.5;63.4 |
| pendulum | safe_0.002_minus_sac | -0.0 | 0.0;-0.0;-0.0 |
| pendulum_mass15 | safe_0.002_minus_planner | +164.8 | 159.7;198.9;135.7 |
| pendulum_mass15 | safe_0.002_minus_sac | -0.1 | 0.0;0.0;-0.2 |
| pendulum_length08 | safe_0.002_minus_planner | +72.9 | 70.7;73.0;74.9 |
| pendulum_length08 | safe_0.002_minus_sac | -0.1 | -0.1;-0.1;-0.1 |
| pendulum_gravity12 | safe_0.002_minus_planner | +188.2 | 156.1;183.8;224.6 |
| pendulum_gravity12 | safe_0.002_minus_sac | +0.3 | -0.0;-0.0;1.1 |
| pendulum_noise005 | safe_0.002_minus_planner | +72.2 | 72.4;77.0;67.2 |
| pendulum_noise005 | safe_0.002_minus_sac | +0.2 | 0.2;0.2;0.2 |
| pendulum_delay1 | safe_0.002_minus_planner | +107.1 | 116.5;117.8;87.0 |
| pendulum_delay1 | safe_0.002_minus_sac | +0.5 | 0.5;0.5;0.5 |
