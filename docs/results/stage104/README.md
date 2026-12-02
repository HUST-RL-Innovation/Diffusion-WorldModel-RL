# Stage10.4 Walker2d (Minari) data and model pipeline

## Dataset

- `mujoco/walker2d/medium-v0`
- downloaded via Minari on a networked machine and copied to hep0
- 1044 episodes / ~1M transitions
- obs 17, action 6
- converted to `data/stage104/walker2d/{train,val}.npz` with 90/10 episode split

## Models

- TD3+BC teacher (`checkpoints/stage104/td3bc_walker_s{43,44,45}.pt`)
- Diffusion BC (`checkpoints/stage104/diffusion_bc_walker_s{43,44,45}.pt`)
- Stage5 5-member world ensemble (`checkpoints/stage104/world_walker_s{43,44,45}.pt`)

## Configs

```text
configs/stage104_td3bc_walker_s{seed}.yaml
configs/stage104_diffusion_bc_walker_s{seed}.yaml
configs/stage104_world_walker_s{seed}.yaml
```

## Scripts

```text
scripts/stage104_prepare_walker2d.py
scripts/stage104_make_configs.py
scripts/stage105_walker_audit.py
scripts/stage106_walker_predictor.py
```

## Caveat

The Minari dataset is not committed to Git; only the conversion and training
commands/configs are. The downloaded HDF5 file is ~210 MB and should be fetched
from Minari when reproducing.
