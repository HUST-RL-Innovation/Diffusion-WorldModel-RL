# Candidate text for the Stage 12.0 paper

These passages assume the corrected crossed evaluation. Keep the original estimates in a transparent analysis note. The [review](论文就绪判断.md) gives the numerical changes and links to reproducible outputs.

## Suggested title

**Matching Search Range to Offline Controllers Under a Calibration Budget**

## Abstract

Offline controllers trained with the same recipe can differ in which actions they benefit from considering at inference time. We study 24 independently seeded model bundles per task on Hopper and Walker2d. Each planner scores 32 diffusion proposals and selects either from all proposals or from the four nearest the base policy's action. We use separate simulator episodes to choose a search range for each bundle. To isolate the value of matching, we compare the resulting assignment with random reassignments that preserve how often each range is used. On held-out starts, matching improves mean return by 203.7 points on Hopper (95% paired interval 122.8 to 267.1) and 56.4 on Walker2d (13.6 to 106.7). In an exploratory Hopper crossover, most of this contrast arises from decisions after the first intervention. These later decisions have up to fifteen opportunities to affect return. A lower-budget selector that also permits direct execution of the base policy shows no clear net gain against a prespecified fixed range after calibration costs are included. The results distinguish the value of identifying model-specific preferences from the return earned by acting on them under a finite deployment budget.

## Figure caption

**Model-specific preferences and the cost of identifying them.** (A) Each mark shows one model bundle's mean deployment return under full-pool search (F) minus local search (L) over 128 shared starts. Bundles are ordered by this difference within each task. Color indicates how many of eight independent calibration batches selected F. (B) The top comparison holds the marginal frequencies of F and L fixed and changes their assignment to bundles. Hopper was the primary test and Walker2d a separate boundary evaluation. The lower two comparisons are exploratory and use prespecified fixed references, F on Hopper and L on Walker2d. The last comparison counts 64 calibration episodes and 128 deployment episodes per selection. Bars show pointwise 95% paired bootstrap intervals. Scores use each task's own return scale.

[Vector figure](range_and_cost.pdf) · [Preview](range_and_cost.png)

## Evaluation and correction note

For each task, the mean test return for each bundle and range uses the same 128 deployment starts. Every one of eight independently calibrated choices for a bundle is evaluated on this complete grid. In a given batch, let z be the indicator that a bundle selects F and let p be the fraction of bundles selecting F. The matching contrast is the average of (z − p) times the paired return difference between F and L, over bundles and batches. This is the expected advantage over a uniform permutation of the assignments, allowing fixed points. It can be positive even when a single fixed range performs as well as the calibrated selector.

After inspecting the initial results, we identified two discrepancies between the written evaluation plan and its implementation. The initial analysis paired each calibration batch with one distinct block of 16 test starts and held the pooled action fixed when resampling bundles. We reanalyzed the original records with the full crossed grid and recomputed pooled choices and reassignment frequencies in every bootstrap draw. These corrections changed the matching estimates from 201.8 to 203.7 on Hopper and from 60.2 to 56.4 on Walker2d. The primary conclusion was unchanged. The lower-budget selector on Walker2d also exceeded its frequency-preserving reassignment control after correction. We used the same trained models, individual calibration choices, and deployment outcomes throughout.

## Interpretation of the crossover

The original four-batch analysis on the new Hopper models estimated a later-decision contribution of 209.7 points and a first-decision contribution of 3.5 points. A sensitivity analysis using all eight calibration batches on the same 64 deployment starts gave 213.7 and 3.5 points, respectively. This decomposition concerns the aggregate effect of up to fifteen later interventions versus one first intervention. It does not identify a per-decision advantage of intervening later. The crossover is a subset of the main evaluation and uses the same newly trained models.
