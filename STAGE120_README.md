# Stage 12.0 — Matching Search Range to Offline Controllers Under a Calibration Budget

This branch collects the Stage 11.9 boundary experiments, the Stage 12.0 new-seed
replication, the corrected analysis, the X01/X02 mechanism follow-ups, and the
current paper draft.

**Branch:** `stage12.0-calibration-budget`  
**Base:** `stage11.8-adaptive-range` (Stage 11.8 and earlier remain available there)  
**Repository:** <https://github.com/HUST-RL-Innovation/Diffusion-WorldModel-RL>  
**Raw data:** not in Git; see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) and
[REPRODUCE.md](REPRODUCE.md).

## Headline result

The corrected crossed evaluation gives:

| Task | LF32 − ShuffleLF32 | 95% CI |
|---|---:|---:|
| Hopper | **+203.69** | **[122.85, 267.05]** |
| Walker2d | **+56.43** | **[13.64, 106.69]** |

The matching contrast is concentrated in later decisions in an exploratory
crossover (X01 old: later +201.63; X02-A new: later +209.73), while first
components and interactions include zero. Under a finite calibration budget, the
current low-budget M8 selector has no clear net deployment gain; LF32's
calibration-adjusted advantage over the fixed reference is also not positive on
Walker2d and its Hopper interval includes zero.

The paper is an empirical/diagnostic study, not a method paper. The claim freeze
is in [ccfa-workfiles/stage120-claim-freeze/CLAIM_EVIDENCE_MATRIX.md](ccfa-workfiles/stage120-claim-freeze/CLAIM_EVIDENCE_MATRIX.md);
the main draft is in [ccfa-workfiles/stage120-paper/PAPER_DRAFT.md](ccfa-workfiles/stage120-paper/PAPER_DRAFT.md).

## What is in this branch

| Path | Contents |
|---|---|
| `STAGE119_RESULTS.md` | Hopper role exchanges (R03) |
| `STAGE119_WALKER_RESULTS.md` | Walker role exchange boundary (R03) |
| `STAGE119_R04_RESULTS.md` | Independent W′/Q′ re-scoring (negative) |
| `STAGE119_P0_RESULTS.md` | FQE-seed disagreement and closed-loop loss (P0) |
| `STAGE120_R05_R08_RESULTS.md` | New-seed R05–R08 replication and M8 deployment |
| `STAGE120_X01_RESULTS.md` | Old-model first/later crossover |
| `STAGE120_X02_RESULTS.md` | New-model crossover, dose, spacing |
| `scripts/stage119/` | Stage 11.9 experiment code and protocols |
| `scripts/stage120/` | Stage 12.0 fit/calibration/deployment/crossover code |
| `scripts/stage120/correction/` | Corrected crossed-grid analysis scripts |
| `docs/results/stage119*` | Stage 11.9 summary tables, figures, READMEs (archives external) |
| `docs/results/stage120_*` | Stage 12.0 summary tables, frozen choices, review outputs |
| `docs/results/stage120_correction/` | Corrected tables, full review code/outputs, Figure 1 |
| `ccfa-workfiles/stage120-paper/` | Paper draft, status, figure, pre-correction draft archive |
| `ccfa-workfiles/stage120-claim-freeze/` | Frozen claim/evidence matrix |

## Important analysis note

The original R08 implementation paired each calibration batch with a fixed
16-start test block and held Pool8 fixed during resampling. The corrected
crossed analysis evaluates every batch's choice on the full 128-start grid and
recomputes shuffle frequencies and Pool8 in each bootstrap draw. The corrected
numbers are used in the paper and reports. The original pre-correction draft is
kept at `ccfa-workfiles/stage120-paper/archive/PAPER_DRAFT_before_correction.md`,
and the pre-correction R08 tables are under
`docs/results/stage120_r08/precorrection/`.

`scripts/stage120/bootstrap.py` and `x01_boot.py` are the earlier analyses;
`scripts/stage120/correction/` and `docs/results/stage120_correction/review/`
contain the corrected analysis. Do not mix the two when reproducing tables.

## Local raw package

The raw archives, R05 models, Stage 11.8–12.0 runs and review outputs are in the
external package described in [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md). They
are intentionally not committed to Git.
