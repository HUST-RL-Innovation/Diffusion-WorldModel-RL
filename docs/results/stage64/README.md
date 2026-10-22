# Stage6.4 task/data/evaluation snapshot

| task | policy | mean | median | tail<-500 | success |
|---|---|---:|---:|---:|---:|
| mountaincar | random | -33.2 | -33.2 | 0.0 | 0.0 |
| mountaincar | zero | 0.0 | 0.0 | 0.0 | 0.0 |
| pendulum | diffusion_bc | -382.7 | -322.3 | 15.0 |  |
| pendulum | diffusion_rl | -236.5 | -183.9 | 2.7 |  |
| pendulum | heuristic | -1162.4 | -1053.8 | 50.0 |  |
| pendulum | mlp_bc | -148.4 | -123.3 | 0.0 |  |
| pendulum | planner | -219.9 | -127.5 | 2.3 |  |
| pendulum | random | -1194.5 | -1136.5 | 50.0 |  |
| pendulum | sac | -144.3 | -122.9 | 0.0 |  |
| pendulum | zero | -1193.6 | -1095.0 | 50.0 |  |
| pendulum_delay1 | diffusion_bc | -427.1 | -368.3 | 18.0 |  |
| pendulum_delay1 | diffusion_rl | -263.0 | -244.7 | 6.3 |  |
| pendulum_delay1 | heuristic | -1321.9 | -1286.3 | 50.0 |  |
| pendulum_delay1 | mlp_bc | -152.9 | -124.4 | 0.0 |  |
| pendulum_delay1 | planner | -260.1 | -226.1 | 5.3 |  |
| pendulum_delay1 | random | -1197.3 | -1148.1 | 50.0 |  |
| pendulum_delay1 | sac | -149.9 | -124.3 | 0.0 |  |
| pendulum_delay1 | zero | -1193.6 | -1095.0 | 50.0 |  |
| pendulum_gravity12 | diffusion_bc | -755.7 | -872.6 | 35.7 |  |
| pendulum_gravity12 | diffusion_rl | -538.2 | -524.0 | 24.0 |  |
| pendulum_gravity12 | heuristic | -1249.8 | -1144.4 | 50.0 |  |
| pendulum_gravity12 | mlp_bc | -790.9 | -852.1 | 46.0 |  |
| pendulum_gravity12 | planner | -373.8 | -354.5 | 11.7 |  |
| pendulum_gravity12 | random | -1262.8 | -1162.7 | 50.0 |  |
| pendulum_gravity12 | sac | -181.6 | -124.8 | 0.0 |  |
| pendulum_gravity12 | zero | -1278.1 | -1162.4 | 50.0 |  |
| pendulum_length08 | diffusion_bc | -541.1 | -474.7 | 23.0 |  |
| pendulum_length08 | diffusion_rl | -298.1 | -243.6 | 8.0 |  |
| pendulum_length08 | heuristic | -1163.2 | -1104.6 | 50.0 |  |
| pendulum_length08 | mlp_bc | -128.7 | -121.4 | 0.0 |  |
| pendulum_length08 | planner | -191.8 | -126.0 | 0.7 |  |
| pendulum_length08 | random | -1281.7 | -1208.0 | 50.0 |  |
| pendulum_length08 | sac | -126.7 | -120.1 | 0.0 |  |
| pendulum_length08 | zero | -1303.7 | -1199.2 | 50.0 |  |
| pendulum_mass15 | diffusion_bc | -602.6 | -686.3 | 29.0 |  |
| pendulum_mass15 | diffusion_rl | -384.2 | -324.9 | 16.3 |  |
| pendulum_mass15 | heuristic | -1229.1 | -1106.2 | 50.0 |  |
| pendulum_mass15 | mlp_bc | -217.3 | -125.5 | 3.0 |  |
| pendulum_mass15 | planner | -349.7 | -292.4 | 12.7 |  |
| pendulum_mass15 | random | -1198.3 | -1123.9 | 50.0 |  |
| pendulum_mass15 | sac | -191.2 | -124.9 | 2.0 |  |
| pendulum_mass15 | zero | -1193.6 | -1095.0 | 50.0 |  |
| pendulum_noise005 | diffusion_bc | -391.0 | -308.2 | 15.7 |  |
| pendulum_noise005 | diffusion_rl | -237.7 | -202.1 | 3.0 |  |
| pendulum_noise005 | heuristic | -1167.3 | -1050.2 | 50.0 |  |
| pendulum_noise005 | mlp_bc | -149.1 | -124.1 | 0.0 |  |
| pendulum_noise005 | planner | -218.3 | -126.6 | 2.3 |  |
| pendulum_noise005 | random | -1194.5 | -1136.5 | 50.0 |  |
| pendulum_noise005 | sac | -145.1 | -123.7 | 0.0 |  |
| pendulum_noise005 | zero | -1193.6 | -1095.0 | 50.0 |  |

OOD degradation vs nominal (same policy, same reset seeds):

| task | policy | delta vs nominal |
|---|---|---:|
| pendulum_delay1 | diffusion_bc | -44.4 |
| pendulum_delay1 | diffusion_rl | -26.5 |
| pendulum_delay1 | heuristic | -159.5 |
| pendulum_delay1 | mlp_bc | -4.4 |
| pendulum_delay1 | planner | -40.2 |
| pendulum_delay1 | random | -2.7 |
| pendulum_delay1 | sac | -5.6 |
| pendulum_delay1 | zero | +0.0 |
| pendulum_gravity12 | diffusion_bc | -373.1 |
| pendulum_gravity12 | diffusion_rl | -301.7 |
| pendulum_gravity12 | heuristic | -87.4 |
| pendulum_gravity12 | mlp_bc | -642.5 |
| pendulum_gravity12 | planner | -154.0 |
| pendulum_gravity12 | random | -68.3 |
| pendulum_gravity12 | sac | -37.3 |
| pendulum_gravity12 | zero | -84.5 |
| pendulum_length08 | diffusion_bc | -158.5 |
| pendulum_length08 | diffusion_rl | -61.6 |
| pendulum_length08 | heuristic | -0.8 |
| pendulum_length08 | mlp_bc | +19.8 |
| pendulum_length08 | planner | +28.0 |
| pendulum_length08 | random | -87.2 |
| pendulum_length08 | sac | +17.6 |
| pendulum_length08 | zero | -110.0 |
| pendulum_mass15 | diffusion_bc | -220.0 |
| pendulum_mass15 | diffusion_rl | -147.7 |
| pendulum_mass15 | heuristic | -66.7 |
| pendulum_mass15 | mlp_bc | -68.8 |
| pendulum_mass15 | planner | -129.8 |
| pendulum_mass15 | random | -3.8 |
| pendulum_mass15 | sac | -46.9 |
| pendulum_mass15 | zero | +0.0 |
| pendulum_noise005 | diffusion_bc | -8.4 |
| pendulum_noise005 | diffusion_rl | -1.2 |
| pendulum_noise005 | heuristic | -4.9 |
| pendulum_noise005 | mlp_bc | -0.7 |
| pendulum_noise005 | planner | +1.5 |
| pendulum_noise005 | random | +0.0 |
| pendulum_noise005 | sac | -0.9 |
| pendulum_noise005 | zero | +0.0 |
