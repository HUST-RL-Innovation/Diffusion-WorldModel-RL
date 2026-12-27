# Stage 13.1 medium-replay split/IQL 2×2 diagnostic (Hopper seed 84)

2026-12-27, written before 2×2 results.

## Motivation

The previous Hopper MR 200k IQL baseline was 790.7 — far below D4RL IQL literature
(~2500–3000). User audit found two candidate causes:

1. episode boundary/split bug (`timeouts` only gave 402 episodes; actual
   `terminals|timeouts` gives 2041; chronological 90/10 split puts high-return
   trajectories in val);
2. IQL policy extraction `beta=0.5` (near BC) instead of standard `beta=3.0`.

## Fixed data

`prepare_d4rl_dataset.py --boundary both --shuffle-split --split-seed 130`:
- 2041 episodes (1837 train / 204 val; 10% val);
- train episode mean 462.3 / P90 997.7; val mean 512.3 / P90 1278.5 (no 2× shift).

## 2×2 single-seed diagnostic (Hopper, 200k IQL, seed 84)

| Condition | Data | IQL beta |
|---|---|---:|
| old_beta05 | old 402-episode chronological split | 0.5 (existing actor) |
| old_beta3 | old split | 3.0 (new) |
| fixed_beta05 | fixed 2041-episode shuffled split | 0.5 (new) |
| fixed_beta3 | fixed split | 3.0 (new) |

All other config values inherit the existing MR IQL config (`tau=0.7`,
batch 256, 200k steps). Evaluate only B = direct actor on 64 standard starts
(650000–650063), no search.

## Decision reading

- Compare B returns; if fixed_beta3 reaches Hopper B ≥ 2000 (literature
  ballpark), the split+beta combination is validated for a later 6-seed rerun.
- If beta-only or split-only drives the change, report which; do not attribute
  everything to one factor. A single seed is diagnostic only; no significance claim.
- Per-node tasks ≤2 for this diagnostic; 3 new training jobs on 3 nodes.
