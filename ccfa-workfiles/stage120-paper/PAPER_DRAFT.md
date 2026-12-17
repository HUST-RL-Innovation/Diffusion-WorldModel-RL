# Matching Search Range to Offline Controllers Under a Calibration Budget

*Content draft for ECAI 2027; formatting and page fitting are not applied.*

## Abstract

Offline controllers trained with the same recipe can differ in which actions they benefit from considering at inference time. We study 24 independently seeded model bundles per task on Hopper and Walker2d. Each planner scores 32 diffusion proposals and selects either from all proposals or from the four nearest the base policy's action. We use separate simulator episodes to choose a search range for each bundle. To isolate the value of matching, we compare the resulting assignment with random reassignments that preserve how often each range is used. On held-out starts, matching improves mean return by 203.7 points on Hopper (95% paired interval 122.8 to 267.1) and 56.4 on Walker2d (13.6 to 106.7). In an exploratory Hopper crossover, most of this contrast arises from decisions after the first intervention; these later decisions have up to fifteen opportunities to affect return. A lower-budget selector that also permits direct execution of the base policy shows no clear net gain against a prespecified fixed range after calibration costs are included. The results distinguish the value of identifying model-specific preferences from the return earned by acting on them under a finite deployment budget.

## 1. Introduction

Offline control with a learned world model separates training from test-time decision making. A frozen controller, a learned model, and a proposal policy generate candidate actions; a scorer ranks them; the chosen action is executed and the process repeats. A basic design choice is how wide the candidate set should be. A local set near the current controller is conservative; the full candidate set can contain better actions, but it also exposes the scorer to a larger range of errors. Prior work has studied candidate selection, trajectory pruning, short-horizon myopia, and the non-monotonicity of Best-of-N sampling [Fujimoto et al., 2019; Zhan et al., 2022; Foffano et al., 2026; Huang et al., 2025]. A separate question is whether the right range is a task constant or a property of the individual trained model.

We study this question with frozen offline controllers on Hopper and Walker2d. The controller supplies a reference action. At each opportunity, a DDPM proposal produces 32 actions. The selector can use the four candidates nearest the reference (L), all 32 (F), the first four (P4), or the reference itself (B). A two-step world-model score with a fitted Q evaluator ranks candidates. The central comparison asks whether a per-model choice between L and F is better than a frequency-preserving random assignment of the same choices.

The answer is positive. We train 24 models per task with new seeds (60–83), freeze them, calibrate eight independent batches per model, and evaluate on 128 independent deployment starts per model. The primary contrast, LF32 minus ShuffleLF32, is 203.7 [122.8, 267.1] on Hopper and 56.4 [13.6, 106.7] on Walker2d. This is not only a statement that more search is good: the matching contrast holds the frequency of L and F fixed and changes only which model receives which range. A fixed strategy can remain competitive even when matching is informative, because matching uses the same range frequencies and does not choose the globally best fixed arm.

We also ask where the matching value is created. A natural explanation is that the first decision changes the state distribution and later decisions inherit the change. We test the alternative with a first/later crossover. In X01 on the old Hopper models, and X02-A on 24 new Hopper models, four arms combine first F/L with later F/L. Weighting by the per-model LF32 choices, the later component is 201.6 [50.0, 310.7] on the old models and 209.7 [118.0, 282.7] on the new models; the first component is -5.6 [-33.1, 21.3] and 3.5 [-10.0, 17.4]. These are aggregate effects of one first opportunity versus up to fifteen later opportunities; they do not identify a per-decision advantage. A dose experiment on old Hopper models increases later L searches after a fixed first F from 0 to 4, 8, and 15; mean return rises, while spacing the same number of searches produces no clear interval.

Finally, we examine whether this matching information is worth acquiring under a finite budget. LF32 spends 64 calibration episodes per model to choose L or F; a cheaper M8 selector spends 24 episodes to choose among B, L, and F. We evaluate both against fixed ranges, a frequency-preserving shuffle of the selector's own assignment, and calibration-adjusted net return. M8 does not display a clear net gain after calibration on either task. LF32's matching advantage does not translate into a positive calibration-adjusted advantage over the prespecified fixed range on Walker2d. The paper therefore separates the value of identifying model-specific preferences from the value of acting on them after paying to identify them.

The contributions are:

1. A new-seed, frozen-model test of model-dependent search-range matching, with a frequency-preserving reassignment control and a calibration/deployment split.
2. A first/later crossover on old and new Hopper models, with aggregate later-versus-first evidence and an exploratory later-search dose experiment.
3. A deployment-value analysis under a calibration budget, including fixed-range, equal-budget, pooled, shuffled, and net-return comparisons.
4. Boundary evidence from role exchanges, independent value re-scoring, and evaluator-seed disagreement; the paper does not claim a new method.

The paper is an empirical/diagnostic study. It does not propose a new planner, scorer, or validated adaptive policy; its positive contribution is a replicated model-level matching effect, and its mechanism evidence is a decomposition of where that contrast appears in the decision sequence.

## 2. Related Work

### 2.1 Candidate selection and test-time search

Candidate selection from a behavior distribution has a long history in offline RL. BCQ constrains actions through a generative model of behavior data and a perturbation network [Fujimoto, Meger, and Precup, 2019]; EMaQ studies action candidates and value ranking [Ghasemipour et al., 2021]. More recent work moves improvement to inference time and studies the value of test-time selection, including selectable headroom for world action models and empirical audits of candidate selection [Gao et al., 2026; Liu et al., 2026]. Our question is narrower: after the training recipe is fixed, is the appropriate range a stable model-specific property, and is the value of matching preserved after calibration costs?

The focus is not a new candidate generator. It is the value of the model–range correspondence when the same recipe is repeatedly trained, while the marginal frequencies of local and full search are held fixed. This separates the value of matching from the value of simply using more or less search.

MOPP uses a learned behavior policy to guide rollouts and prunes uncertain trajectories [Zhan et al., 2022]. D-MPC learns a diffusion proposal and a diffusion dynamics model for online MPC [Zhou et al., 2025]. Our setting freezes actor, proposal, world model, and evaluator; we vary candidate range and the calibration/deployment protocol rather than proposing a new planner.

### 2.2 Short-horizon scoring and selection myopia

Decision-Aligned Selection argues that prediction error that reorders candidates is different from average prediction error [Lu et al., 2026]. Advantage-Guided Diffusion observes that short-horizon reward guidance is myopic and proposes advantage guidance [Foffano et al., 2026]. Best-of-N analyses show that scaling inference-time candidates can degrade performance under an imperfect scorer [Huang et al., 2025]. We find a related but distinct phenomenon in offline control: the relevant choice is not only how many candidates are drawn, but whether the model is served by a local or full range, and the estimated benefit is concentrated in later decisions. We do not propose a new scorer.

### 2.3 Offline RL and evaluation

We use IQL-style offline controllers [Kostrikov et al., 2022], TD3+BC as a baseline in earlier diagnostics [Fujimoto and Gu, 2021], DDPM proposal policies [Janner et al., 2022], and fitted Q evaluation (FQE) [Le et al., 2019]. Minari supplies the public offline datasets [Minari]. Evaluation separates calibration from deployment: choices are made on one batch of starts and tested on independent starts. This matters for any claim about adaptive selection, because reusing the deployment starts would make calibration look better than it is.

## 3. Setting and Protocol

### 3.1 Frozen offline planner

Let `s` be the observation and `a` the action. A frozen IQL actor `π` supplies a reference action. At each opportunity, a frozen DDPM proposal generates 32 candidates. The selector can use only the four candidates nearest `π(s)` in Euclidean distance (L), all 32 (F), the first four (P4), or `π(s)` itself (B). Candidates are scored with a two-step model rollout plus terminal Q from a frozen fitted evaluator; continuation uses `π`; the disagreement penalty is 1 and the discount is 0.99. The model does not infer true termination.

An episode starts with `π` acting for 5–24 steps. From the first opportunity, a new decision is allowed every five steps, up to 16 opportunities and 1000 environment steps; official early termination is retained. All arms share reset starts and the per-reset noise stream.

### 3.2 New-seed replication

R05 trains 48 new models: Hopper and Walker2d, 24 seeds each (60–83), each with an IQL actor, matched FQE, DDPM proposal, and five-member residual world model (192 checkpoint files). A 32-episode boundary smoke test is run, then all models are frozen.

R06 calibrates each model in eight independent batches of 32 shared starts (Walker 610000–610255; Hopper 620000–620255). Each batch evaluates B, L, and F. LF32 chooses L or F using all 32 starts; M8 chooses B/L/F from the first 8; LF12 chooses L/F from the first 12; M32 is a high-budget reference. Pool8 uses the same first-8 records but selects one arm per task and batch after averaging over all 24 models. All choices are frozen before deployment.

R07 evaluates each model on 128 independent deployment starts (Walker 630000–630127; Hopper 640000–640127), with B, L, F, and P4 measured once per start. The total is 768 calibration shards (36,864 episodes) and 384 deployment shards (24,576 episodes): 61,440 formal episodes.

### 3.3 Selectors and statistics

LF32 is the per-model L/F choice from calibration; ShuffleLF32 takes the expectation over assignments that preserve each batch's L/F frequency. M8 is the per-model B/L/F choice from the first eight starts; ShuffleM8 uses the analogous frequency-preserving expectation. T is fixed before deployment: Hopper F and Walker L. The net M8–T contrast charges calibration:

```text
NetM8−T = [128 × (deployment M8 − deployment T)
           + 24 × (first-8 calibration B/L/F mean − first-8 T mean)] / 152.
```

The analogous LF32 cost analysis charges the 64 calibration episodes and 128 deployment episodes:

```text
NetLF32−T = [128 × (deployment LF32 − deployment T)
             + 64 × (calibration L/F mean − calibration T mean)] / 192.
```

The primary test is Hopper LF32−ShuffleLF32. The secondary family has eight comparisons per task: M8−B, L, F, P4, Pool8, ShuffleM8, LF12, and NetM8−T; Bonferroni intervals use 0.025/8 and 1−0.025/8 quantiles. Intervals use 20,000 paired bootstrap replicates (master seed 119120), resampling 24 models, eight complete batches, and 128 deployment starts; all arms and selectors share the sampled indices, and shuffle frequencies and Pool8 choices are recomputed. Tasks are not pooled.

### 3.4 Analysis correction

The initial R08 analysis paired each calibration batch with one distinct block of 16 deployment starts and held the Pool8 choice fixed when resampling models. The corrected analysis evaluates every batch's choice on the full 128-start deployment grid and recomputes frequency-preserving shuffle and Pool8 choices in every bootstrap draw. The correction changes the primary estimates from 201.8 to 203.7 on Hopper and from 60.2 to 56.4 on Walker2d; the primary conclusion is unchanged. It also changes the lower-budget Walker result (M8−ShuffleM8 now excludes zero at the adjusted level) and the Hopper M8 net estimate from -3.0 to +0.9, still with an interval including zero. The same trained models, individual calibration choices, and deployment outcomes are used. The original analysis and corrected outputs are kept separately; the corrected tables are used throughout this draft. This is a reanalysis of frozen records, not the original pre-registered analysis code.

A second analysis correction concerns the X01 weights. The earlier weight file treated all non-F cases as not selecting F, including cases that selected B; using the actual LF32 two-way choices gives a total of 196.06 rather than 196.40. The corrected X01 values are used in Section 5. X02-A is reported on the original four-batch weights, with an all-eight-batch sensitivity analysis on the same 64 starts; it is a new-model subset analysis, not an exact decomposition of the 128-start primary test.

## 4. Model-Dependent Search Range Replicates

**Table 1** reports the primary matching contrast and the cost analysis. On new models, LF32 beats ShuffleLF32 by 203.69 [122.85, 267.05] on Hopper and 56.43 [13.64, 106.69] on Walker2d. The earlier analysis on the old models gave 196.06 and 54.78. Removing any one of the 24 models leaves the Hopper contrast between 187.57 and 214.94 and the Walker contrast between 37.79 and 61.95. The result is not driven by a single controller.

**Table 1. Search-range matching and calibration cost (20,000 paired bootstrap).**

| Task | LF32−Shuffle | 95% CI | LF32−T | 95% CI | Net LF32−T | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Hopper | **+203.69** | **[122.85, 267.05]** | +85.84 | [32.45, 151.62] | +6.87 | [-59.21, 79.42] |
| Walker2d | **+56.43** | **[13.64, 106.69]** | -13.15 | [-50.22, 28.11] | -67.75 | [-101.96, -26.76] |

The matching contrast and the fixed-reference contrast answer different questions. On Walker, LF32 remains below fixed L, yet matching is positive because random reassignment still forces the same number of F uses; assigning F to the models that tolerate it reduces the damage. The net rows add calibration cost and are exploratory; they show that the value of identifying a preference can be offset by the episodes spent identifying it. Hopper's net point estimate is positive but its interval includes zero; Walker's net interval is negative.

The model direction is also heterogeneous: Hopper has 15/24 models with positive F−L point estimates, Walker2d has 3/24. The LF32 choices therefore do not encode a uniform “more search is better” rule. The algebraic decomposition of the same matching contrast gives an exploratory F−P4 component of 92.13 and P4−L component of 111.57 on Hopper, and 35.07 and 21.35 on Walker2d. These are accounting identities for the same return contrast, not independent causal contributions.

![Model-specific preferences and the cost of identifying them.](figures/range_and_cost.png)

**Figure 1. Model-specific preferences and the cost of identifying them.** (A) Each mark is one model bundle's mean deployment return under full-pool search (F) minus local search (L) over 128 shared starts, ordered within each task; color indicates how many of eight calibration batches chose F. (B) The top comparison fixes the marginal frequencies of F and L and changes their assignment to bundles; Hopper is the primary test and Walker2d is a separate boundary. The lower comparisons use prespecified fixed references and the last includes 64 calibration plus 128 deployment episodes per selection. Bars are pointwise 95% paired bootstrap intervals; scores use each task's own return scale.

## 5. Where Does the Benefit Come From?

### 5.1 First versus later decisions

We define four arms from the first and later search ranges: FF, LL, FL, LF. In a 64-start episode, the first opportunity uses the first range and the remaining up to 15 opportunities use the later range. For each model and start:

```text
first = [(FF−LF)+(FL−LL)]/2
later = [(FF−FL)+(LF−LL)]/2
interaction = FF−FL−LF+LL
total = FF−LL = first+later.
```

X01 collects FL/LF on the old Hopper models while reusing FF/LL; X02-A repeats the crossover on 24 new Hopper models, with FF/LL taken from frozen R07 deployment and FL/LF newly collected (3,072 episodes). X02-A is a 64-start subset; it is not an exact decomposition of the 128-start primary test.

**Table 2. First/later decomposition, weighted by the relevant LF32 choices.**

| Study | first | later | interaction | total |
|---|---:|---:|---:|---:|
| X01 old (52–59) | -5.57 [-33.05, 21.34] | **+201.63 [49.98, 310.69]** | +14.97 [-39.47, 80.41] | +196.06 [46.59, 308.90] |
| X02-A new (60–83), 4-batch | +3.51 [-9.95, 17.36] | **+209.73 [117.95, 282.67]** | -2.03 [-27.48, 23.08] | +213.23 [120.38, 287.94] |
| X02-A same 64 starts, all 8 batches | +3.50 [-10.04, 17.37] | **+213.70 [128.09, 282.57]** | -0.41 [-26.39, 24.65] | +217.20 [130.58, 288.01] |

The pattern is the same on old and new models: later is large and positive; first is centered near zero and its interval includes zero; the interaction interval includes zero. This does not show that the first decision has no effect. It shows that, in the current timing, the aggregate later component accounts for most of the matching contrast, while a stable first component is not detected. The first decision has one opportunity; later decisions have up to fifteen. Differences between these groups cannot be read as per-decision causal strengths, and the interaction evidence does not support a claim that later searches are more important than earlier searches in general.

### 5.2 Dose and spacing (exploratory, appendix)

X02-B fixes the first choice and varies the number of later searches on the old Hopper models. After a fixed first F, mean return rises from 813.6 with no later search to 827.4, 925.2, and 1040.4 with 4, 8, and 15 later L searches; after a fixed first L, it rises from 789.0 to 889.0, 987.9, and 1071.3 with 4, 8, and 15 later F searches. These are exploratory means on 8 old models and 64 starts; seven new arms and four reused arms were run. Spacing eight searches over opportunities 1,3,…,15 instead of the first eight changes return by +18.0 [-46.8, 109.9]. The full table is in Appendix A. The dose is not a pure count effect because the later range also changes; we use it only as descriptive support for the later-search localization.

## 6. Low-Budget Deployment Value Is Not Established

M8 spends 24 calibration episodes per model per batch to choose among B, L, and F. The question is whether this lower-cost three-way selection has deployment value after charging calibration. Table 3 reports the eight secondary comparisons. Positive intervals are highlighted only when the Bonferroni-adjusted interval excludes zero.

**Table 3. M8 secondary comparisons (estimate and Bonferroni-adjusted 95% interval).**

| Contrast | Hopper | Walker2d |
|---|---:|---:|
| M8 − B | +633.60 [328.91, 987.75] | +36.98 [-86.93, 175.32] |
| M8 − L | +376.96 [128.67, 671.90] | +37.21 [-104.65, 200.77] |
| M8 − F | +58.27 [-28.20, 161.07] | +379.73 [158.20, 639.55] |
| M8 − P4 | +174.36 [47.80, 312.32] | +333.28 [132.53, 568.02] |
| M8 − Pool8 | +58.27 [-27.96, 179.27] | +37.01 [-83.12, 150.01] |
| M8 − ShuffleM8 | +213.13 [97.91, 319.22] | **+101.34 [18.63, 192.86]** |
| M8 − LF12 | -2.04 [-30.13, 29.79] | +77.86 [-45.56, 243.16] |
| NetM8 − T | +0.92 [-94.04, 112.92] | +16.24 [-109.57, 164.96] |

On Hopper, M8 clearly beats B, L, and P4, and it beats the frequency-preserving shuffle of its own choices. It does not reliably beat fixed full search F, the pooled selector Pool8, or the equal-budget two-way selector LF12. Its net return is +0.92 with an interval including zero. On Walker2d, M8 beats F and P4; after correction it also exceeds its own frequency-preserving shuffle; the intervals for B, L, Pool8, LF12, and net return include zero. The deployment claim therefore does not pass the pre-specified conjunction. The same-budget comparison does not support spending part of the calibration budget on B: M8−LF12 is -2.0 on Hopper and +77.9 on Walker2d, both intervals including zero.

The descriptive fixed-arm levels make the tension visible: Hopper LF32 1523.1 and M32 1520.3 are above M8 1495.5; Walker LF32 2086.7 and M32 2194.7 are above M8 2137.1. These are not the primary test, but they show why low-budget selection should not be promoted without the net and comparator checks. The matching result says information about model-specific preferences is available; it does not say that the current calibration budget is the best way to buy it.

## 7. Component Probes and Negative Results

### 7.1 Role exchanges do not give a cross-task Q mechanism

A four-role exchange on Hopper separates the actual executor E, the neighborhood anchor H, the imagined continuation C, and the terminal FQE Q. On Hopper, E and Q reach the pre-specified stability criterion on F−L; H and C do not. E also passes F−P4 and P4−L. On Walker, only E on F−L survives; Q does not. The Q result is therefore Hopper-only and cannot be presented as a general mechanism. E changes pre-first states as well as later control, so its effect is not a pure ranking effect.

### 7.2 Independent W′/Q′ re-scoring does not supply a different decision

R04 trains independent W′ (init seed 20000+s) and Q′ (fit seed 10000+s) for the old models. On 512 validation state-pools per task, the original W/Q select aF and aL; the independent scorers re-score the fixed actions without re-selection. All eight Hopper models still choose F, no model chooses L, and the frequency-preserving matched−shuffle contrast is exactly zero on both old deployment grids. The old-group gate requires both L and F to be chosen and positive matched contrasts; it fails. This does not establish that the failure is caused by scorer correlation; it establishes only that this independent re-scoring rule does not provide a different range decision.

### 7.3 FQE-seed disagreement does not synchronize with closed-loop loss

P0 fixes Hopper actor 52 and trains five FQE evaluators with different fit seeds. As K increases from 4 to 32, pairwise agreement decreases from 0.520 to 0.234, and branch selection regret increases from 0.028 to 0.116. However, closed-loop return improves from 731.4 at K=4 to 1055.7 at K=16, and K=32 is 883.7, not below K=4; the K32−K4 interval includes zero. The candidate-set oracle also changes with K, so the regret increase cannot be read as the selected action becoming worse. The full chain “evaluator disagreement → regret → actual loss” is not established by P0.

### 7.4 Earlier candidate-scaling context

An earlier diagnostic on Pendulum, Lunar, and Walker found that candidate count is not monotone: a weak diffusion proposal without a trust region could lose return when K grew from 4 to 32, while a trust region or a strong proposal removed or reversed the effect; true short dynamics with the same terminal Q still selected poorly. That work motivates the range question but does not establish the new-seed model-dependent result; we keep it as context and do not use it for deployment claims.

## 8. Discussion and Limitations

The experiments support a two-level account. At the model level, the preferred range is stable enough to produce matching gains on new controllers. At the trajectory level, the estimated matching contrast is concentrated in the aggregate later component, with an exploratory dose relation and no detected first or spacing effect. The distinction matters for method design: a useful selector should consider later decisions and the cost of learning preferences, not merely choose a range once or reuse a single first-action score.

The deployment result is deliberately negative. M8 does not pass the joint requirement of beating fixed full search, the pooled selector, the equal-budget two-way selector, and the calibration-adjusted net return. LF32's matching advantage does not yield a positive calibration-adjusted advantage over fixed T on Walker2d, and its Hopper net interval includes zero. W′/Q′ re-scoring fails its old gate. We therefore do not claim a new method. A credible next method would need to predict, before deployment, which models benefit from local or full later searches, and would need to beat both fixed-range and equal-budget comparators after paying for calibration.

Limitations are substantial. The study covers Hopper and Walker2d with frozen IQL controllers; it does not establish behavior for other offline algorithms, proposal families, or real robots. X02-A uses 64 deployment starts rather than all 128; X02-B is on old models and does not test a new-seed dose. The first-versus-later decomposition has unequal exposure and changes range as well as count in the dose arms. Q is not a cross-task mechanism. P0 does not establish value-error causality. The earlier candidate-scaling diagnostic is context, not a claim in the new replication.

## 9. Conclusion

Search range is not a task-constant hyperparameter. For frozen offline controllers, matching each model to a local or full search range replicates on new training seeds and improves over a frequency-preserving reassignment on both Hopper and Walker2d. The matching contrast is concentrated in later decisions in an exploratory crossover, and a dose experiment suggests a relation with the number of later searches; the first component and spacing are not stable. Under a finite calibration budget, however, the current lower-budget selector does not deliver a clear net deployment gain, and independent re-scoring, role exchanges, and evaluator-seed disagreement do not supply a validated method or a general cross-task mechanism. These results define a credible empirical phenomenon and a clear boundary for the next adaptive-search method.

## References

- Fujimoto, Meger, and Precup. *Off-Policy Deep Reinforcement Learning without Exploration (BCQ).* ICML 2019. https://proceedings.mlr.press/v97/fujimoto19a.html
- Ghasemipour et al. *EMaQ: Expected-Max Q-Learning Operator for Simple Yet Effective Offline and Online RL.* ICML 2021. https://proceedings.mlr.press/v139/ghasemipour21a.html
- Zhan, Zhu, and Xu. *Model-Based Offline Planning with Trajectory Pruning.* IJCAI 2022. https://www.ijcai.org/proceedings/2022/516
- Zhou et al. *Diffusion Model Predictive Control.* TMLR 2025. https://mlanthology.org/tmlr/2025/zhou2025tmlr-diffusion/
- Lu et al. *When Do Better Visual World Models Make Better Plans? Decision-Aligned Selection for Latent Planning.* arXiv:2611.28919, 2026. https://arxiv.org/abs/2611.28919
- Foffano et al. *Advantage-Guided Diffusion for Model-Based Reinforcement Learning.* arXiv:2604.09035, 2026. https://arxiv.org/abs/2604.09035
- Huang et al. *Is Best-of-N the Best of Them? Coverage, Scaling, and Optimality in Inference-Time Alignment.* ICML 2025. https://mlanthology.org/icml/2025/huang2025icml-bestofn/
- Kostrikov, Nair, and Levine. *Offline Reinforcement Learning with Implicit Q-Learning.* arXiv:2110.06169, 2022. https://arxiv.org/abs/2110.06169
- Fujimoto and Gu. *A Minimalist Approach to Offline Reinforcement Learning.* arXiv:2106.06860, 2021. https://arxiv.org/abs/2106.06860
- Janner et al. *Planning with Diffusion for Flexible Behavior Synthesis.* arXiv:2205.09991, 2022. https://arxiv.org/abs/2205.09991
- Ajay et al. *Decision Diffuser: Is Conditional Generative Modeling All You Need for Decision Making?* arXiv:2211.15661, 2022. https://arxiv.org/abs/2211.15661
- Le, Voloshin, and Yue. *Batch Policy Learning under Constraints.* ICML 2019. https://proceedings.mlr.press/v97/le19a.html
- Minari. *A Python library for offline reinforcement learning datasets.* https://minari.farama.org/
- Gao et al. *How Much Can Best-of-N Help a World Action Model? Measuring Selectable Headroom and Realizing It in Closed Loop.* arXiv:2610.37196, 2026. https://arxiv.org/abs/2610.37196
- Liu et al. *When Does Test-Time Search Help World Action Models? An Empirical Audit of Candidate Selection and Simulator Integrity.* arXiv:2610.41970, 2026. https://arxiv.org/abs/2610.41970

## Appendix A. X02-B dose and spacing (exploratory, old models)

**Table 4. Later-search intervention arms on old Hopper models (8 models, 64 starts).**

| First | Later schedule | Mean return |
|---|---|---:|
| F | none (F0) | 813.6 |
| F | L at 1–4 | 827.4 |
| F | L at 1–8 | 925.2 |
| F | L at 1,3,…,15 | 943.2 |
| F | L at 1–15 | 1040.4 |
| F | F at 1–15 | 1074.6 |
| L | none (L0) | 789.0 |
| L | F at 1–4 | 889.0 |
| L | F at 1–8 | 987.9 |
| L | F at 1–15 | 1071.3 |
| L | L at 1–15 | 1012.0 |

The 11 arms consist of seven new arms and four arms reused from X01. The FL4 mean is 827.4 (not 828.4). The increases with later-search count are exploratory; the dose arms also change the later range, and the old-model setting does not replicate the dose on the new seeds.
