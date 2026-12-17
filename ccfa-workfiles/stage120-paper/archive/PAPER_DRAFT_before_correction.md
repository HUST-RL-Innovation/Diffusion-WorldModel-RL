# When Does More Search Help? Model-Dependent Search Ranges and Subsequent Decisions in Offline Control

*Content draft for ECAI 2027; formatting and page fitting are not applied.*

## Abstract

Offline controllers are often paired with a learned world model and a proposal distribution, and a test-time selector chooses among candidate actions. It is tempting to treat the search range as a fixed hyperparameter: either use a small local set or search all candidates. We show that the appropriate range is model-dependent, that this dependence replicates on newly trained controllers, and that its benefit comes mainly from repeated later decisions rather than from the first decision. In Hopper and Walker2d, a calibration-based per-model choice between the four nearest actions and all 32 candidates beats a frequency-preserving shuffle of the same choice; the new-seed gains are 201.8 [118.7, 268.0] and 60.2 [7.4, 119.0], close to earlier estimates of 196.1 and 54.8. A first-versus-later crossover, replicated on 24 new Hopper models, attributes the gain to later searches: the weighted later term is 209.7 [118.8, 282.0], while the first term is 3.5 [-9.8, 17.2]. Increasing the number of later searches from 4 to 8 to 15 raises return from 828.4 to 925.2 to 1040.4 after a fixed first choice; spacing is not established. A low-budget three-way selector (M8) does not beat fixed full search, a pooled selector, or an equal-budget two-way selector, and has no positive net deployment return. Independent value re-scoring, role exchanges, and FQE-seed disagreement do not supply a validated mechanism or method. The result is an empirical account of when search range matters and a boundary on what low-budget adaptation can currently claim.

## 1. Introduction

Model-based offline control often separates learning from test-time search. A frozen controller and a learned world model propose candidate actions; a scorer ranks them; the best candidate is executed, and the loop repeats. A central design choice is how many candidates to consider. A local set close to the current controller is conservative; a full set may contain better actions but exposes the scorer to a wider range of errors. Prior work has studied candidate selection, trajectory pruning, short-horizon myopia, and the non-monotonicity of Best-of-N sampling [Fujimoto et al., 2019; Zhan et al., 2022; Foffano et al., 2026; Huang et al., 2025]. What remains unclear is whether the right range is a property of the task, or of the individual trained model, and where in the trajectory the benefit is created.

We study this question with frozen offline controllers on Hopper and Walker2d. The controller supplies a reference action. At each opportunity, a DDPM proposal produces 32 actions. The selector can use only the four candidates nearest the reference (L), all 32 (F), the first four (P4), or the reference action itself (B). A two-step world-model score with a fitted Q evaluator ranks candidates. The key empirical question is whether a per-model choice between L and F is better than a frequency-preserving random assignment of the same choices.

The answer is yes, on new training seeds. We train 24 new models per task (seeds 60–83), freeze them, calibrate eight independent batches per model, and evaluate on 128 independent deployment starts per model. The primary contrast, LF32 minus ShuffleLF32, is 201.8 [118.7, 268.0] on Hopper and 60.2 [7.4, 119.0] on Walker2d. The estimates are close to the earlier values of 196.1 and 54.8. The LF32 choices also preserve the model-dependent pattern: Walker controllers mostly choose local search (153 L vs. 39 F), Hopper controllers mostly choose full search (121 F vs. 71 L).

Why does range matching help? A natural explanation is that the first decision changes the state distribution, and later decisions inherit that change. We test the alternative with a first/later crossover. In X01 on old Hopper models, and X02-A on 24 new Hopper models, four arms combine first F/L with later F/L. Weighting by the LF32 choices and bootstrapping over models, batches, and starts, the later component is 202.2 [47.8, 311.6] on the old models and 209.7 [118.8, 282.1] on the new models; the first component is -5.8 [-33.8, 20.4] and 3.5 [-9.8, 17.2]. A dose experiment on old Hopper models increases the number of later L searches after a fixed first F from 0 to 4, 8, and 15; mean return rises from 813.6 to 828.4, 925.2, and 1040.4. Spacing eight searches apart instead of eight consecutive searches changes the mean by only 18.0 [-46.2, 106.9].

We also test whether a lower-cost three-way selector, M8, can turn the phenomenon into deployment value. M8 uses the first eight calibration starts to choose among B, L, and F. Although M8 beats several fixed arms on Hopper, it does not reliably beat fixed F, the pooled selector, or the equal-budget two-way selector LF12; its net return including calibration is indistinguishable from zero. On Walker2d, M8 beats only F and P4 among the main comparators. The deployment claim is therefore not established.

The contributions are:

1. A new-seed, frozen-model replication of model-dependent search-range matching, with calibration/deployment separation and a frequency-preserving shuffle control.
2. A first-versus-later crossover and a later-search dose experiment showing that repeated later decisions, not the first decision, account for most of the range benefit.
3. A negative deployment result: low-budget three-way selection is not yet justified against fixed full search, a pooled selector, or an equal-budget two-way selector.
4. Boundary evidence from component exchanges and independent evaluation: terminal-value effects are Hopper-specific, independent W′/Q′ re-scoring fails, and FQE-seed disagreement does not synchronize with closed-loop loss.

The paper is diagnostic. It does not propose a new planner or a validated adaptive policy. Earlier diagnostics in this project found that candidate count can be non-monotone under a weak proposal and no trust region; we use that observation as motivation, not as the main claim of this paper.

## 2. Related Work

### 2.1 Candidate selection and test-time search

Candidate selection from a behavior distribution has a long history in offline RL. BCQ constrains the action to a generative model of the behavior data and a perturbation network [Fujimoto et al., 2019]; EMaQ studies action candidates and value ranking [Ghasemipour et al., 2021]. More recent work moves improvement explicitly to inference time, including selectable headroom and search-signal analyses [Selectable Headroom, 2026; When Does Test-Time Search Help, 2026]. We share the view that selection is a distinct object from training. Our question is narrower and more structural: whether the appropriate candidate range is a stable, model-specific property, and whether the first or later selections create the benefit.

Offline model-based planning with trajectory pruning, MOPP, uses a learned behavior policy to guide rollouts and prunes uncertain trajectories [Zhan et al., 2022]. D-MPC learns a diffusion proposal and a diffusion dynamics model for online MPC [Zhou et al., 2025]. Our setting freezes actor, proposal, world model, and evaluator; we vary the candidate range and the calibration/deployment protocol rather than proposing a new planner.

### 2.2 Short-horizon scoring and selection myopia

Decision-Aligned Selection argues that a model's prediction error that reorders candidates is different from its average prediction error [Lu et al., 2026]. Advantage-Guided Diffusion observes that short-horizon reward guidance is myopic and proposes advantage guidance [Foffano et al., 2026]. Best-of-N analyses show that scaling inference-time candidates can degrade performance under an imperfect scorer [Huang et al., 2025]. We find an analogous but distinct phenomenon in offline control: the issue is not only how many candidates are drawn, but whether the model is served by a local or a full range, and the benefit is concentrated in later decisions. We do not propose a new scorer; the component probes are designed to bound what the data can support.

### 2.3 Offline RL and evaluation

We use IQL-style offline controllers [Kostrikov et al., 2022], TD3+BC as a baseline in the earlier diagnostic [Fujimoto and Gu, 2021], DDPM proposal policies [Janner et al., 2022], and fitted Q evaluation (FQE) [Le et al., 2019]. Minari provides the public offline datasets [Minari]. The evaluation separates calibration from deployment: choices are made on one batch of starts and tested on independent starts. This matters for any claim about adaptive selection, because reusing the deployment starts would make calibration look better than it is.

## 3. Setting and Protocol

### 3.1 Frozen offline planner

Let `s` be the observation and `a` the action. A frozen IQL actor `π` supplies a reference action. At each opportunity, a frozen DDPM proposal generates 32 candidates. The selector can use only the four candidates nearest `π(s)` in Euclidean distance (L), all 32 (F), the first four (P4), or `π(s)` itself (B). Candidates are scored with a two-step model rollout plus terminal Q from a frozen fitted evaluator; continuation in the model uses `π`; the disagreement penalty is 1 and the discount is 0.99. No true termination is predicted by the model.

An episode starts with `π` acting for 5–24 steps. From the first opportunity, a new decision is allowed every five steps, up to 16 opportunities and 1000 environment steps; official early termination is retained. All arms share reset starts and the per-reset noise stream.

### 3.2 New-seed replication

R05 trains 48 new models: Hopper and Walker2d, 24 seeds each (60–83), each with IQL actor, matched FQE, DDPM proposal, and five-member residual world model. These are 192 checkpoint files. A 32-episode boundary smoke test is run, then all models are frozen.

R06 calibrates each model in eight independent batches of 32 shared starts (Walker 610000–610255; Hopper 620000–620255). Each batch evaluates B, L, and F. LF32 chooses between L and F from all 32 starts; M8 chooses B/L/F from the first 8; LF12 chooses L/F from the first 12; M32 is a high-budget reference. Pool8 uses the same first-8 records but selects one arm per task and batch after averaging over all 24 models. All choices are frozen before deployment.

R07 evaluates each model on 128 independent deployment starts (Walker 630000–630127; Hopper 640000–640127), with B, L, F, and P4 measured once per start. The total is 768 calibration shards (36,864 episodes) and 384 deployment shards (24,576 episodes), 61,440 formal episodes.

### 3.3 Selectors and statistics

LF32 is the per-model L/F choice from calibration; ShuffleLF32 averages the same L/F choices over all permutations that preserve the batch frequency. M8 is the per-model B/L/F choice from the first eight starts; ShuffleM8 does the analogous frequency-preserving average. T is a fixed task choice before deployment: Hopper F and Walker L. The net M8–T contrast charges the cost of calibration:

```text
NetM8−T = [128 × (deployment M8 − deployment T)
           + 24 × (first-8 calibration B/L/F mean − first-8 T mean)] / 152.
```

The primary test is Hopper LF32−ShuffleLF32. The secondary family has eight comparisons per task: M8−B, L, F, P4, Pool8, ShuffleM8, LF12, and NetM8−T; Bonferroni intervals use 0.025/8 and 1−0.025/8 quantiles. All intervals use 20,000 paired bootstrap replicates (master seed 119120), resampling 24 models, eight complete batches, and 128 deployment starts; all arms and selectors share the sampled indices, and shuffle frequencies and Pool8 choices are recomputed. Tasks are not pooled.

## 4. Model-Dependent Search Range Replicates

Table 1 reports the primary contrast. On new models, LF32 beats ShuffleLF32 by 201.8 [118.7, 268.0] on Hopper and 60.2 [7.4, 119.0] on Walker2d. The earlier estimates on the old models were 196.1 and 54.8. Removing any one of the 24 models leaves the Hopper contrast between 185.5 and 213.0 and the Walker contrast between 42.3 and 66.0. The result is not driven by a single controller.

**Table 1. LF32 − ShuffleLF32 on new and old models (20,000 paired bootstrap).**

| Task | New-seed LF32−Shuffle | 95% CI | Old-seed estimate |
|---|---:|---:|---:|
| Hopper | +201.79 | [118.73, 267.96] | +196.06 |
| Walker2d | +60.22 | [7.36, 118.99] | +54.78 |

The choices are also stable in direction. LF32 selects L 153 times and F 39 times on Walker, and F 121 times and L 71 times on Hopper, out of 192 model-batches. The local/full pattern is therefore not an artifact of one task’s fixed preference. The result is a model-level matching effect: a rule that gives all models the same range would lose the correlation between a model and the range it needs.

## 5. Where Does the Benefit Come From?

### 5.1 First versus later decisions

We define four arms from the first and later search ranges: FF, LL, FL, LF. In a 64-start episode, the first opportunity uses the first range; the remaining up to 15 opportunities use the later range. For each model and start:

```text
first = [(FF−LF)+(FL−LL)]/2
later = [(FF−FL)+(LF−LL)]/2
interaction = FF−FL−LF+LL
total = FF−LL = first+later.
```

X01 collects FL/LF on the old Hopper models while reusing FF/LL; X02-A repeats the crossover on 24 new Hopper models, with FF/LL taken from the frozen R07 deployment and FL/LF newly collected (3,072 episodes). Both use 20,000 paired bootstrap resamples over models, calibration batches, and starts.

**Table 2. First/later decomposition, weighted by the relevant LF32 choices.**

| Study | first | later | interaction | total |
|---|---:|---:|---:|---:|
| X01 old (52–59) | -5.83 [-33.83, 20.35] | **+202.23 [47.77, 311.56]** | +13.50 [-41.00, 77.93] | +196.40 [44.36, 309.29] |
| X02-A new (60–83) | +3.51 [-9.81, 17.15] | **+209.73 [118.83, 282.05]** | -2.03 [-27.89, 22.52] | +213.23 [120.29, 287.77] |

The pattern is the same on old and new models: later is large and positive; first is centered near zero and its interval includes zero; the interaction interval includes zero. This does not show that the first decision has no effect. It shows that, at the current sample size and with one first opportunity versus up to fifteen later opportunities, a stable first-decision effect is not detected. The exposure difference also means that the first and later coefficients cannot be compared as per-decision causal strengths.

### 5.2 Dose of later searches

X02-B fixes the first choice and varies the number of later searches on the old Hopper models. F0/L0 perform only the first F/L decision and return control to the actor; FL4/FL8/FL15 perform 4, 8, or 15 later L searches after the first F; LF4/LF8/LF15 perform 4, 8, or 15 later F searches after the first L.

**Table 3. Mean return as a function of later-search count (8 old Hopper models, 64 starts).**

| First | Later count 0 | 4 | 8 | 15 |
|---|---:|---:|---:|---:|
| F, later L | 813.6 | 828.4 | 925.2 | 1040.4 |
| L, later F | 789.0 | 889.0 | 987.9 | 1071.3 |

Relative to F0, FL4 is +13.8 [-4.5, 43.6], FL8 is +111.6 [18.7, 258.7], and FL15 is +226.8 [45.8, 457.4]. Moving from 4 to 8 later searches adds 97.8 [15.5, 227.7], and from 8 to 15 adds 115.2 [13.0, 238.4]. The corresponding L-first contrasts are +100.0 [5.1, 270.3] for LF4−L0, +198.9 [20.1, 410.5] for LF8−L0, and +282.3 [-57.1, 666.9] for LF15−L0.

Spacing eight later searches across opportunities 1,3,…,15 instead of using opportunities 1–8 changes return by +18.0 [-46.2, 106.9]. We do not find a stable spacing effect. Across all contrasts, F0→FL15 changes both the number and the range of later searches; the data show a dose of later searches, not a pure causal effect of count alone.

## 6. Low-Budget Deployment Value Is Not Established

M8 spends 24 calibration episodes per model per batch to choose among B, L, and F. The question is whether this lower-cost three-way selection has deployment value after charging calibration. Table 4 reports the eight secondary comparisons. Positive intervals are highlighted only when the Bonferroni-adjusted interval excludes zero.

**Table 4. M8 secondary comparisons (estimate and Bonferroni-adjusted 95% interval).**

| Contrast | Hopper | Walker2d |
|---|---:|---:|
| M8 − B | +628.95 [319.13, 988.45] | +33.97 [-130.69, 192.40] |
| M8 − L | +372.30 [121.56, 679.52] | +34.20 [-155.19, 228.46] |
| M8 − F | +53.61 [-42.45, 165.11] | +376.72 [129.37, 676.96] |
| M8 − P4 | +169.70 [23.49, 327.18] | +330.27 [91.98, 608.53] |
| M8 − Pool8 | +53.61 [-42.45, 165.11] | +26.68 [-134.18, 183.53] |
| M8 − ShuffleM8 | +208.35 [84.18, 318.20] | +98.05 [-16.47, 211.12] |
| M8 − LF12 | -6.76 [-45.01, 22.23] | +66.38 [-85.13, 240.89] |
| NetM8 − T | -3.00 [-101.92, 117.18] | +13.70 [-147.50, 182.77] |

On Hopper, M8 clearly beats B, L, and P4, and it also beats the frequency-preserving shuffle of its own choices. It does not reliably beat fixed full search F, the pooled selector Pool8, or the equal-budget two-way selector LF12, and its net return is negative with an interval crossing zero. On Walker2d, M8 beats only F and P4; the other intervals cross zero. The deployment claim therefore fails its pre-specified conjunction. The same-budget comparison does not support spending part of the calibration budget on B: M8−LF12 is -6.8 on Hopper and +66.4 on Walker2d, both with intervals including zero.

The descriptive fixed-arm levels are consistent with this reading: Hopper LF32 1523.6 and M32 1521.4 are above M8 1490.9; Walker LF32 2083.4 and M32 2206.9 are above M8 2134.1. These are not the primary test, but they show why low-budget selection should not be promoted without the net and comparator checks.

## 7. Component Probes and Negative Results

### 7.1 Role exchanges do not give a cross-task Q mechanism

A four-role exchange on Hopper separates the actual executor E, the neighborhood anchor H, the imagined continuation C, and the terminal FQE Q. On Hopper, E and Q reach the pre-specified stability criterion on F−L; H and C do not. E also passes F−P4 and P4−L. On Walker, only E on F−L survives; Q does not. The Q result is therefore Hopper-only and cannot be presented as a general mechanism. E changes pre-first states as well as later control, so its effect is not a pure ranking effect.

### 7.2 Independent W′/Q′ re-scoring fails

R04 trains independent W′ (init seed 20000+s) and Q′ (fit seed 10000+s) for the old models. On 512 validation state-pools per task, the original W/Q select aF and aL; the independent scorers re-score the fixed actions without re-selection. All eight Hopper models still choose F, no model chooses L, and the frequency-preserving matched−shuffle contrast is exactly zero on both old deployment grids. The old-group gate requires both L and F to be chosen and positive matched contrasts; it fails. The independent scorer is too correlated with the original to supply a different range decision.

### 7.3 FQE-seed disagreement does not synchronize with closed-loop loss

P0 fixes Hopper actor 52 and trains five FQE evaluators with different fit seeds. As K increases from 4 to 32, pairwise agreement decreases from 0.520 to 0.234, and branch selection regret increases from 0.028 to 0.116. However, closed-loop return improves from 731.4 at K=4 to 1055.7 at K=16, and K=32 is 883.7, not below K=4; the K32−K4 interval includes zero. The full chain “evaluator disagreement → regret → actual loss” is not established by P0.

### 7.4 Earlier candidate-scaling context

An earlier diagnostic on Pendulum, Lunar, and Walker found that candidate count is not monotone: a weak diffusion proposal without a trust region could lose return when K grew from 4 to 32, while a trust region or a strong proposal removed or reversed the effect; true short dynamics with the same terminal Q still selected poorly. That work motivates the range question but does not establish the new-seed model-dependent result; we keep it as context and do not use it for the deployment claims.

## 8. Discussion and Limitations

The experiments support a two-level account. At the model level, the preferred range is stable enough to produce matching gains on new controllers. At the trajectory level, those gains arise mainly from repeated later searches, with a dose of later search count and no detected first-decision or spacing effect. The distinction matters for method design: a useful selector should allocate later searches, not merely choose a range once or re-score a single first action.

The deployment result is deliberately negative. M8 does not pass the joint requirement of beating fixed F, the pooled selector, the equal-budget two-way selector, and the calibration-adjusted net return. Independent W′/Q′ re-scoring fails its old gate. We therefore do not claim a new method. The most defensible next method would need to predict, before deployment, which models benefit from later local or full searches, and would need to beat both the fixed-range and equal-budget comparators in a fresh calibration/test split.

Limitations are substantial. The study covers Hopper and Walker2d with frozen IQL controllers; it does not establish behavior for other offline algorithms, other proposal families, or real robots. X02-A uses 64 deployment starts rather than all 128; X02-B is on old models and does not test a new-seed dose. The first-versus-later decomposition has unequal exposure and changes range as well as count in the dose arms. Q is not a cross-task mechanism. P0 does not establish value-error causality. The old candidate-scaling diagnostic is context, not a claim in the new replication.

## 9. Conclusion

Search range is not a task-constant hyperparameter. For frozen offline controllers, a per-model choice between local and full-pool search replicates on new training seeds and improves over a frequency-preserving shuffle on both Hopper and Walker2d. The benefit is created mainly by repeated later searches: a first/later crossover on old and new models assigns the effect to the later term, a dose experiment shows increasing returns with later-search count, and spacing is not established. A low-budget three-way selector does not yet turn this into deployment value, and independent re-scoring, role exchanges, and evaluator-seed disagreement do not supply a validated method or a general cross-task mechanism. These results define a credible empirical phenomenon and a clear boundary for the next adaptive-search method.

## References

- Fujimoto, Mook, and Gu. *Off-Policy Deep Reinforcement Learning without Exploration (BCQ).* ICML 2019. https://proceedings.mlr.press/v97/fujimoto19a.html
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
- Selectable Headroom. *Selectable Headroom: Estimating the Value of Test-Time Selection.* arXiv:2610.37196, 2026. https://arxiv.org/html/2610.37196v2
- *When Does Test-Time Search Help?* arXiv:2610.41970, 2026. https://arxiv.org/abs/2610.41970
