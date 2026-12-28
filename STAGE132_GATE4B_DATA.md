# Gate 4B offline h_data values (recorded before Phase C evaluation)

2026-12-28, computed from training split `terminals` flags only (no online
interaction, no outcome peeking).

| Cell / training data | transitions | terminal count | h_data |
|---|---:|---:|---:|
| Hopper medium (`runs/stage115_local_rank_20261212/hopper/train.npz`) | 896,108 | 582 | 0.0006495 |
| Walker medium (`data/stage104/walker2d/train.npz`) | 900,214 | 51 | 0.00005665 |
| HalfCheetah medium (`data/stage130/halfcheetah_medium/train.npz`) | 900,000 | 0 | 0.0 |

TD3+BC uses the same Hopper/Walker medium data; MR is excluded by B2 gate.

HR-Search routing (frozen in `STAGE132_GATE4B_PROTOCOL.md`):
- h_data == 0 → F_H0 (HalfCheetah);
- h_data > 0 → TR16 (Hopper and Walker, IQL/TD3+BC).
