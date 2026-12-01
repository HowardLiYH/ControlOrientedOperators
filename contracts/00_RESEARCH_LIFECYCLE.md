# Rigorous Research Lifecycle

**Reusable research operating manual for mathematical machine learning, dynamical systems, control, continual learning, and computational science**  
Version 1.0 · 1 December 2026 · Research planning, not a claim of completed research

## How to use this document

Use this manual at the start of a new project and at every scientific decision point. It is meant to be a living research contract, not an instruction to create dozens of documents before running one calculation. For early work, a single notebook and a short decision memo can cover several deliverables. For a confirmatory experiment or a paper, make the contract precise enough that an independent researcher can reproduce and challenge the conclusions.

The four implementation files accompanying this manual instantiate it for control-relevant continual memory (A), control-sensitive approximation under misspecification (B), shared dynamics adaptation (C), and control-oriented PDE operators (D). Each distinguishes **authorized feasibility work**, **conditional future method development**, and **unapproved reporting experiments**. Their numerical defaults are proposals to review, not empirical findings.

### Contents

1. [Research philosophy and lessons from GAUSE](#1-research-philosophy-and-lessons-from-gause)
2. [Lifecycle at a glance](#2-lifecycle-at-a-glance)
3. [Discovery and formulation: steps 1–4](#3-discovery-and-formulation-steps-14)
4. [Method and exploratory development: steps 5–6](#4-method-and-exploratory-development-steps-56)
5. [Prospective experimental design: step 7](#5-prospective-experimental-design-step-7)
6. [Verification and execution: steps 8–9](#6-verification-and-execution-steps-89)
7. [Independent validation and interpretation: steps 10–11](#7-independent-validation-and-interpretation-steps-1011)
8. [Manuscript and reproducibility: step 12](#8-manuscript-and-reproducibility-step-12)
9. [Parallel projects, iteration, and AI-assisted research](#9-parallel-projects-iteration-and-ai-assisted-research)
10. [Templates and checklists](#10-templates-and-checklists)
11. [Sources and further reading](#11-sources-and-further-reading)

---

## 1. Research philosophy and lessons from GAUSE

The unit of progress is a resolved scientific question, not a feature, commit, run, or successful-looking plot. A functioning implementation, a novel mathematical idea, an empirical advantage, and a publishable contribution are four distinct things.

The completed GAUSE program provides valuable empirical evidence but not a validated superior algorithm. The main findings are traceable to the pinned reports below. These are reported results from the existing project; this manual does not independently rerun them.

| Existing finding | Methodological lesson for future work |
|---|---|
| Stage 5C: relaxed matching improved calibration prediction by 14.63% (SGD) and 19.49% (A-GEM), but failed retention requirements. | Separate acquisition, retention, and overall success. Do not collapse different outcomes into a weighted score selected after results. |
| Stage 6B: GEM eliminated sampled individual-gradient conflicts but did not establish A1 retention repair. | Mathematical satisfaction of a surrogate condition is not evidence that the intended functional outcome is achieved. |
| Stage 7A: fine-grained composition showed modest prediction gains over a routing-matched control; mandatory sharing did not establish superiority. | Compare against a control that differs only in the mechanism being investigated. A comparison changing topology and route count cannot isolate sharing. |
| Stage 7B: top-2 per input with approximately 96.1% per-expert batch-update opportunity under A-GEM. | Distinguish inference sparsity, update eligibility, actual changes, and functional interference. |
| Stage 9A: C always trained one pair; simpler external methods and the monolith beat it across reporting orders on a CLEAR recurrence adaptation. | Test strong simple and external baselines early, and validate on a genuinely different problem before extensive internal optimization. |

Preserve the strongest practices from GAUSE: versioned protocols, separation of evaluator and learner, exact reference checks, explicit resource accounting, complete reporting of negative results, and environment-level inference. Improve their timing: perform the cheap disconfirming tests before elaborate architecture development. Do not treat additional mechanisms as the default response to every negative finding.

**Five non-negotiable principles**

- Problem before algorithm: the question must be meaningful even if the favored method is never implemented.
- Mathematics before complexity: state assumptions, derive what the mechanism should do, and distinguish known results from new proof obligations.
- Baselines before ambition: if a simple, fair existing method solves the problem, narrow or stop.
- Independent validation early: reserve external evaluation conditions, but use a small development-only physical or alternative-family pilot before expensive confirmation.
- Claims follow evidence: negative, mixed, and inconclusive results are outcomes, not excuses to change the criteria retroactively.

### Evidence vocabulary

| Label | Meaning |
|---|---|
| Established | A documented result of prior literature or a completed proof under explicit assumptions. Cite the source. |
| Derived | Mathematics or an exact illustrative calculation verified in this project. Not necessarily original. |
| Proposed | An untested hypothesis, algorithm, theorem target, metric, or experimental choice. |
| Exploratory | Evidence generated while inspecting results or developing the method. Generates hypotheses, not confirmation. |
| Confirmatory | Evidence from a prospectively frozen method, protocol and analysis on untouched conditions. |
| Independent validation | A separate family, benchmark, population or implementation appropriate to the intended generalization claim. |
| Open | Unknown, blocked, unproved, or not yet established. |

Use these labels in reports, figures, READMEs, and manuscripts. A source lock is not external peer review; passing code tests is not empirical superiority; a new random seed is not a new data-generating problem.

## 2. Lifecycle at a glance

```mermaid
flowchart TD
    A[1. Find a narrow scientific question] --> B[2. Closest-literature and novelty audit]
    B --> C[3. Mathematical formulation]
    C --> D[4. Strong baseline and resource feasibility]
    D --> E{Nontrivial gap remains?}
    E -->|No| S[Stop, narrow or redirect]
    E -->|Yes| F[5. Derive one candidate contribution]
    F --> G[6. Bounded exploratory pilot plus early external pilot]
    G --> H{Mechanism and feasibility credible?}
    H -->|No| S
    H -->|Specific new hypothesis| F
    H -->|Yes| I[7. Freeze experimental protocol]
    I --> J[8. Verify mathematics, code, sources, resources]
    J --> K{All validity gates pass?}
    K -->|No| J
    K -->|Yes| L[9. Confirmatory experiment]
    L --> M[10. Independent validation of frozen method]
    M --> N[11. Interpret and decide]
    N -->|Justified new question, fresh data| C
    N -->|Supported scoped conclusion| O[12. Manuscript and reproducibility]
    S --> O
```

The diagram shows logical dependencies rather than mandatory serial paperwork. Literature review, mathematical derivation, and implementation of classical fixtures can proceed in parallel. An early physical **development** pilot can precede confirmation; it must not consume the reserved external **reporting** conditions. Independent validation may be planned before fitting and executed in the same locked study when that is efficient.

| Step | Required question | Minimum deliverable | Decision |
|---:|---|---|---|
| 1 | What unresolved phenomenon matters? | Problem brief and falsifier | Is the question worth pursuing? |
| 2 | What has already been established? | Closest-work matrix | Is there a plausible gap? |
| 3 | What is the exact problem? | Definitions, assumptions, objective, information contract | Is the hypothesis coherent and testable? |
| 4 | Is the problem nontrivial? | Classical baseline, counterexamples, budget arithmetic | Is a new method needed? |
| 5 | What precisely changes? | Candidate mechanism or theorem target and matched control | Can the contribution be isolated? |
| 6 | Does it work in development? | Small pilot, diagnostics, external development check | Is confirmation justified? |
| 7 | What would count as evidence? | Frozen protocol and analysis plan | Are claims and comparisons fair? |
| 8 | Does the implementation actually match? | Tests, source/data locks, empirical resource preflight | Is reporting valid and feasible? |
| 9 | What does untouched evidence show? | Raw runs, complete statistics, failures | Positive, mixed, negative, or inconclusive? |
| 10 | Does the effect transfer? | Frozen independent evaluation | What generalization is warranted? |
| 11 | What have we learned? | Claim matrix, alternative explanations, next decision | Conclude or justify a new hypothesis |
| 12 | How can others verify it? | Manuscript, code, reproducibility package | Author/independent review |

## 3. Discovery and formulation: steps 1–4

### Step 1 — Find a narrow research problem

Start with an observation or theoretical limitation. Explain why the problem matters in terms of a system, a decision, a mathematical principle, or a practically meaningful resource constraint. Separate the broad research area from the paper-sized question.

A useful problem brief contains:

- **Domain:** e.g. system identification under recurring dynamics, not all of physical intelligence.
- **Phenomenon:** an observed or theoretically plausible failure with a specific consequence.
- **Research question:** one question stated without naming a favored architecture.
- **Hypothesis:** the expected relationship or intervention effect.
- **Null or alternative explanation:** simple methods suffice, observed gain is due to capacity, the mechanism measures the wrong surrogate, or the representation is misspecified.
- **Falsification condition:** an observable outcome or counterexample that would make the hypothesis untenable in its stated domain.
- **Contribution type:** theorem, method, mechanism study, benchmark, or negative result.
- **Scope exclusions:** what the paper will *not* try to solve.
- **Importance and application:** why a constraint, metric, or assumption is natural rather than manufactured to defeat a baseline.

Example: “Can retention of control-sensitive model information, rather than prediction-sensitive information, reduce return-time control regret at the same memory budget in labeled recurring linear systems?” This is better than “build a superior continual world model with MoE.” It names a mechanism contrast, a target outcome, an information setting, and a resource axis.

**Gate G1:** If the question is merely “combine X and Y,” rewrite it. If no plausible falsifier can be stated, narrow it. If the actual scientific question changes later, version the brief and explain why.

### Step 2 — Literature review and novelty audit

Perform targeted prior-art research before making a novelty claim. Do not infer that an idea is new from a failed keyword search or from its absence in a survey. Read the closest papers' methods, formal assumptions, theorems, and supplementary materials; inspect code when an empirical reproduction is relevant. Include classical literature, contemporary direct competitors, and papers that could invalidate the proposed contribution. Recent preprints must be labeled as such.

For each query, record search date, exact search terms, database/site, selection rationale, stable source link, version or DOI, and how much was read. Use forward/backward citation chasing for the closest work. Verify title, authors, year, equations, and theorem identifiers against primary sources; do not invent citations. If source access is partial, state what remains unread. A title/abstract screening is not a full novelty audit.

| Field for literature matrix | Required detail |
|---|---|
| Citation and version | Title, authors, venue/year, stable URL, source/commit where code is used |
| Reading status | Abstract screened / relevant sections read / proof checked / code verified |
| Problem and information | Observed vs hidden contexts, stationary vs nonstationary dynamics, data access, feedback policy |
| Model and decision objective | Parameterization, prediction and control loss, constraints |
| Algorithm | Exact intervention, what state persists, what is updated |
| Theorem | Statement, conditions, rate/dependence, proof technique, limits |
| Empirical evidence | Baselines, environments, resources, tuning, weaknesses |
| Overlap with our claim | Which part already exists? |
| Material distinction | Which different condition, question or result could matter? |
| Implication | Adopt baseline, reproduce result, revise hypothesis, or stop |

Separate **technical equivalence** from a cosmetic difference in notation. For example, task-optimal exploration already uses model-task geometry; replacing a data-acquisition objective with a retention objective is a candidate distinction only if the two problems are genuinely different under the available information and resources. Also compare against sufficient-statistics methods, task-aware compression, and consolidation before declaring a new memory method.

**Gate G2:** Produce a one-paragraph claim that does not assert “first” or “novel” without evidence. If an equivalent method or theorem already exists, reproduce it as a baseline or redirect. A remaining gap is a research hypothesis, not a certificate of originality.

### Step 3 — Mathematical formulation

Define the object of study, dimensions, coordinate convention, information sets, stochastic assumptions, and resources before coding the candidate. Write the mathematical estimand, not just the training loss.

For controlled dynamical systems, a useful starting point is

$$x_{t+1}=F_{r_t}(x_t,u_t)+w_t,$$

where the state, action, regime and disturbance must be defined. For a linear system, $F_r(x,u)=A_rx+B_ru$. A learner observes a causal history $\mathcal F_t$, an action (or an externally supplied action), and possibly context metadata. It predicts before seeing the successor. After observing the allowed feedback, it updates its persistent state. The evaluator has a different information set. State which of the true dynamics, physical descriptors, goal/cost matrices, disturbance law, task identity, simulator reset access, and schedule are visible to each party and when.

A finite-horizon cost is

$$J_F(\kappa)=\mathbb E\left[\sum_{t=0}^{H-1}\ell(x_t,u_t)+\ell_f(x_H)\right],\quad u_t=\kappa_t(x_t).$$

The learned model may minimize a predictive loss, but the primary estimand may be $J_F(\kappa_{\widehat F})-J_F(\kappa_F^*)$ or a matched cost difference. Explain which reference is truly optimal and which is only a numerical approximate reference. A control metric evaluated on the same learned model is not an actual closed-loop metric.

Specify:

- Assumptions: full or partial state observation, bounded inputs, stationary within-regime behavior, known vs unknown costs, additive vs state-dependent noise, stability/detectability assumptions where needed.
- Model class: explain why a shared model can or cannot represent multiple tasks. Do not force incompatible targets into an unconditioned model and call the failure forgetting.
- Training access: data trajectories vs independent resets, behavior policy vs learner-driven interaction, what is stored, replay access, allowed solver calls.
- Objective and constraints: what is minimized, what is matched, how safety/instability is measured.
- Identifiability: rank and excitation, latent factor ambiguity, measurement and parameter scaling, multiple models inducing the same control behavior.
- Known mathematics: reproduce standard results with assumptions and proof references. Keep candidate lemmas separate from established theory.
- Counterexamples: construct a minimal situation where the proposed relationship fails or an apparently different loss gives the same estimator.

Example: constant nonsingular output weighting does not change an unconstrained multi-output least-squares solution when all outputs have the same full-rank design. Derive it before proposing a weighted loss. If the class is misspecified through a structural restriction, the conclusion can change.

**Gate G3:** Another researcher should be able to reconstruct the mathematical problem. If assumptions conflict, resolve them explicitly; do not silently implement a convenient different problem.

### Step 4 — Baseline feasibility, problem-existence tests, and resource analysis

Before candidate implementation, reproduce the simplest relevant solution. Ask why the new method is needed. Include strong classical methods appropriate to the exact information contract, not just a weak neural or sequential baseline.

For recurring labeled linear systems, for example, ridge sufficient statistics retain all past quadratic estimation information:

$$G_r=\beta I+\sum z_tz_t^\top,\qquad S_r=\sum x_{t+1}z_t^\top,\qquad \widehat\Theta_r=S_rG_r^{-1},\quad z_t=[x_t;u_t].$$

Use a solve instead of an explicit inverse. An exact model bank, a sufficient-statistics bank, and a controller bank for fixed objectives can make a complex memory scheme unnecessary. The storage calculations must include all persistent state and metadata, not only the candidate's headline memory.

**Analytical feasibility arithmetic:** for $n$ state and $m$ input coordinates, let $p=n+m$, $d_0=np$. A full dynamics snapshot uses $d_0$ numbers, packed ridge statistics use $p(p+1)/2+np$, and a dense rank-$k$ sketch of a shared $d$-dimensional model with projected anchor uses $k(d+1)$ numbers. The sketch can be larger than the model bank even at rank one. Low rank does not automatically mean low memory. Consider how total storage changes with regime count and cost family, and count shared state exactly once.

Use an initial development-only comparison to establish:

- the performance level of strong existing methods and whether the metric has useful headroom;
- whether the effect survives appropriate model capacity and data controls;
- whether the candidate addresses a real information, approximation, numerical, or computational limitation;
- whether the budget corresponds to a plausible application rather than a contrived value;
- whether an independent simulator/data source can be obtained, pinned and verified without extensive engineering.

**Resource gate:** use a small explicitly bounded pilot. For the four current projects, the recommended initial cap is 1,800 CPU-seconds each, 7,200 total across all four, one numerical thread per scientific process and no more than two scientific processes concurrently. Measure actual CPU, not just wall time. The cap includes failed scientific runs, tests, analysis, and a declared routine-work allowance. These are proposed startup limits, not measured runtimes or authorization to launch a larger study. No GPU/cloud spending is required. A resource mismatch should trigger review, not weaker baselines.

**Gate G4:** If a cheap established method satisfies the desired objective and resources, recommend no-go or a genuinely different question. The baseline result itself is progress. Never shrink memory, remove a competitor, or create a special task distribution after observing that the candidate is unnecessary.

## 4. Method and exploratory development: steps 5–6

### Step 5 — Derive one identifiable contribution

A good intervention follows a chain:

```
Observed limitation -> mathematical explanation -> one change -> predicted consequence
                         |                              |
                     assumptions                    matched control
```

State the proposed input/output, persistent state, update order, objective, equations, pseudocode, dimensions, corner cases, initialization, and cost. For each change, ask: can the effect be separated from a change in capacity, information, optimizer, tuning, or computational work? If several things necessarily change, describe the experiment as a complete-system comparison rather than a one-factor ablation.

Use a matched mechanistic control. A control-sensitive quadratic memory penalty, for example, should be compared to a prediction-sensitive penalty using the same rank, parameterization, anchors, update solver, scale convention, and allowed memory. The candidate does not get extra true-dynamics information to estimate its importance metric. Oracle calculations are permitted as evaluator-only diagnostics with clearly labeled unmatched information.

**Proof targets:** distinguish equivalence, counterexample, upper/lower bound, identifiability, statistical estimation, convergence, or stability. State the exact theorem sought and what is already known. A useful result explains failure conditions or a resource trade-off. For any local quadratic expansion around an acquired model, include the first-order term unless the true objective is stationary there; verify regularity and control of higher-order remainder. Do not label standard Taylor expansions, Riccati recursion, or eigenvalue truncation as a new theorem.

**Gate G5:** the candidate has a testable mechanism and a direct comparator. If theory shows the mechanism is redundant or infeasible, conclude the branch. If there is a plausible proof gap, record it rather than pretending a conditional inequality is a guarantee.

### Step 6 — Bounded exploration and an early external pilot

Exploratory studies are the appropriate place to inspect failure cases, try a small hyperparameter grid, refine a hypothesis, and verify that a model class is sensible. The important boundary is whether the data will later be used to make a confirmatory claim.

Plan one short development round: a minimal analytic fixture, a few related but distinct synthetic systems, a strong baseline, a mechanism diagnostic, and one small development-only external/physical-family check. When a simulator cannot be installed or the necessary data cannot be verified, record the blocker and use only the previously declared fallback if it answers the same question. Do not claim an external pilot passed if none was run.

Require a before/after interpretation of the mechanism. For a task-aware metric, compare the estimated and evaluator-only true geometry, spectral tail, angle between principal directions, local predicted regret versus realized regret, and the point where the approximation ceases to be useful. For a shared basis, check rank, excitation and held-out representation error. For PDE learning, check grid convergence, time integration, and classical reduction before any neural operator.

**Do not overfit the research program.** A large sweep of variants on the same benchmark can create selection bias even when each later run uses new seeds. Record every attempted method, all failures and the reason for selecting the next question. A promising pilot is motivation, not a final confidence interval. Do not repeatedly evaluate the same supposedly held-out conditions.

**Gate G6:** there must be a plausible mechanism, a nontrivial baseline gap, a credible resource contract and an external development route. Otherwise stop, revise the question (using fresh development conditions), or switch to a better option. No automatic large confirmatory run follows a positive pilot.

## 5. Prospective experimental design: step 7

### 5.1 Claim, estimand, experimental unit, and controls

Write the exact planned claim in one sentence. Name the candidate, strongest relevant reference, population of systems, information/resources held fixed, primary metric, direction of benefit, and practical magnitude. A single main estimand is preferable to a dozen vaguely related scores.

For a lower-is-better cost, define independent system-level paired differences $d_i=J_i^{\rm candidate}-J_i^{\rm ref}$. A system, environment family draw, or independently sampled dataset is often the unit, not a transition, evaluation time, or seed multiplied by another nested replicate. If two initializations or multiple rollouts share a system, aggregate them within that system before inference or specify a hierarchical model. Multiple schedules on one fixed dataset support conditional order-randomization inference, not population inference across datasets.

| Variable | Specification required |
|---|---|
| Intervention | Precisely what changes in the learning procedure |
| Primary outcome | One metric aligned with the claim and its aggregation |
| Secondary outcomes | Mechanism diagnostics, retention, predictive accuracy, effort, failure rate |
| Controls | Capacity, data, goals, initial conditions, resource allowance, solver, model class where appropriate |
| Nuisance factors | System draws, disturbances, initialization, task ordering |
| Failure definition | Nonfinite state, solver error, divergent or constraint-violating trajectory, data leak |
| Inferential unit | Independent unit and nested/paired observations |

Use matched exogenous identification tapes when the question concerns estimation. For online feedback comparisons, controllers produce different state distributions; match initial-state laws, disturbance streams, interaction counts, and observation rules rather than insisting on identical realized trajectories. Do not let an evaluator probe become extra training data.

### 5.2 Benchmark hierarchy and data separation

- Level 0: hand-computable and analytic engineering cases.
- Level 1: controlled synthetic dynamics with explicit assumptions and known evaluator truth.
- Level 2: independently maintained physical simulator or a meaningfully different problem family. Use a development subset early and reserve independent reporting conditions.
- Level 3: broader robustness, different dimensions, objectives, constraints, real systems where justified by a surviving claim.

A benchmark is an instrument for answering a question. Verify data and source availability, version/licensing, split provenance, exact duplicate or group dependence risks relevant to the claim, train/eval isolation, dimensions, observation interface, and numerical/physical validity. The CLEAR experience shows that reproducibility blockers are distinct from negative algorithm results. Fix data-contract issues prospectively, preserve failed audits, and do not relax thresholds merely to continue.

Define separate seed namespaces, manifests and access permissions for `development`, `confirmation` and `external_validation`. A reporting seed must not have been used for choosing generators, initialization, thresholds, ranks, methods or hyperparameters. Freeze the reporting population rule before generation. Hash only actually acquired source/data artifacts; a publisher's checksum is not a locally verified checksum. If conditions are rejected by predeclared physical/identifiability checks, log every rejection and the accepted population. Do not reject based on comparative outcomes.

### 5.3 Baselines, ablations, and fidelity

Include a strong simple baseline, an applicable established method, a matched mechanistic control, and a resource/capacity reference. An oracle can identify remaining headroom but is not a deployable competitor. Include exact statistics or full models even if they exceed the proposed budget; label them resource-unmatched rather than exclude them. If the candidate loses to the strongest feasible reference, that is a material result.

For a published method: pin the relevant source version and record the precise equations, information, hyperparameters and adapter diff. Test the objective on hand-calculated fixtures. A necessary bounded-resource adaptation should be named as such; do not present it as a faithful full reproduction if key components are omitted. Resolve material ambiguities before reporting or stop. Do not add a new reference after seeing a favorable result and then treat its comparison as preregistered.

### 5.4 Fair resource and hyperparameter accounting

Specify separate ceilings for model capacity, persistent learner state, temporary/scratch state, observations or simulator interactions, replay accesses, planning/controller solves, and total compute. Count all weights, statistics, anchors, bases, calibration/correlation state, optimizer moments, RNG state, metadata and shared upstream models. Count training-only teacher models and their data/compute separately from deployed models. Count full history retained in a file or closure if the learner can read it. Evaluator artifacts are allowed outside learner memory but must be inaccessible to the learner.

Same ceiling is not identical realized use. Report both. For compression claims, compare a memory–performance frontier or an appropriately designed noninferiority study at a smaller byte budget; equal rank does not imply equal bytes. Account for actual solver calls, matrix factorizations, rollouts, number of data examples, wall time, user+system CPU seconds including child processes, peak RSS, and observer overhead. Do not equate sparse serving with low learning compute.

Declare tuning ranges, objective, seeds, early stopping, and budget. Use the same development information and comparable tuning opportunities for baselines. A shared hyperparameter is useful for matched interventions when scientifically justified; otherwise choose per-method settings fairly. Preserve all tuning trials and select only from development results. Preflight must match the complete planned reporting workload, including expensive evaluation, checkpoints and analysis. Reserve CPU and disk for final verification. If the cap would be exceeded, stop before opening outcomes rather than silently thinning the matrix.

### 5.5 Metrics and statistical decision rules

Choose a primary outcome that answers the problem. In control, usually realized closed-loop cost or regret on the actual plant, not model-prediction MSE alone. For recurrence, report acquisition level, cost immediately on return before new feedback, adaptation curve, worst-regime harm, prediction and rollout error separately. A small forgetting increment after poor acquisition is not a success.

Use normalized costs only with a scale fixed independently of candidate outcomes, such as $\max(J^*,s_{\min})$ in consistent units, and report absolute values as well. If $J^*$ is approximate, label the normalized quantity appropriately; do not call it exact regret. Avoid division by near-zero baseline losses or a post-hoc epsilon.

For $N$ independent paired system-level effects,

$$\bar d=\frac1N\sum_i d_i,\qquad s_d^2=\frac1{N-1}\sum_i(d_i-\bar d)^2,$$

$$\bar d\pm t_{N-1,0.975}\frac{s_d}{\sqrt N}.$$

A paired t interval uses suitable independence and approximate distributional assumptions. For heavy-tailed costs or clustered systems, consider a prospectively specified paired bootstrap or robust/hierarchical analysis; resample independent units, not correlated steps. Define exact handling of constants, nonfinite values, failure penalties, missing arms and denominators. A material validity failure is not a seed that may be discarded.

A planning approximation for a two-sided paired test is

$$N\approx\left(\frac{(z_{1-\alpha/2}+z_{1-\beta})\sigma_d}{\delta}\right)^2.$$

Estimate variability on development units and choose a meaningful effect $\delta$ in the same units. This normal approximation is not a final power calculation; account for multiplicity, clustering, variance uncertainty and small samples. Twelve systems may be reasonable or insufficient; justify precision rather than copy GAUSE's sample size.

Define the claim type before the experiment:

| Claim | Lower-is-better example |
|---|---|
| Statistical superiority | Test $H_0:\mu_d\ge0$ vs $H_1:\mu_d<0$ with a prospective directional test, or predeclare a two-sided test and favorable direction. |
| Practically meaningful superiority | Test $H_0:\mu_d\ge-\delta$ vs $H_1:\mu_d<-\delta$; a one-sided upper confidence bound below $-\delta$ supports the stronger claim. |
| Noninferiority | Test $H_0:\mu_d\ge\Delta$ vs $H_1:\mu_d<\Delta$; upper bound below the allowed positive harm margin. |
| Equivalence | Both one-sided bounds inside $[-\Delta,\Delta]$ under a properly defined equivalence procedure. |
| Resource advantage | Demonstrate the declared resource saving and the matching performance/noninferiority conditions. |

A point estimate beyond a practical threshold with an interval excluding zero is a **decision gate**, not statistical proof that the true benefit exceeds that threshold. Choose explicitly which criterion is used. A nonsignificant difference does not establish noninferiority/equivalence. Specify whether the inference is descriptive or confirmatory.

Limit the primary comparison family to the main scientific question and the strongest relevant references. If several formal tests contribute to success, adjust the family prospectively (e.g. Holm: sort p-values and compare $p_{(i)}\le\alpha/(M-i+1)$ until failure). Publish all raw and adjusted p-values, effect sizes, uncertainty and direction. Do not add tests for attractive endpoints after observing results. Plot ordinary vs simultaneous intervals with clear labels. A retention/safety guard may be operational rather than a population guarantee; state its scope. Do not combine multiple weak metrics into a new weighted score after seeing results.

### 5.6 What to freeze before reporting

- [ ] Research question, hypothesis, scope and explicit alternative explanations.
- [ ] Exact candidate and all reference algorithms, initialization, tuning procedure and selected values.
- [ ] System/data version, splits, population, seed rules, context and goal interface.
- [ ] Primary estimand, sample-size rationale, statistical unit, uncertainty, practical threshold and multiplicity.
- [ ] Failure handling, missing runs, operational guard criteria, secondary diagnostics and resource limits.
- [ ] Evaluation code, observer isolation, expected run count, measured preflight and source/dependency/data hashes.
- [ ] Stop rule, approved changes policy and person responsible for review.

A Git commit and manifest establish provenance. External timestamped registration may be appropriate for high-stakes confirmation. Do not claim preregistration merely because a protocol file exists after results.

## 6. Verification and execution: steps 8–9

### Step 8 — Verify implementation, sources, causality, and numerical behavior

Verification asks whether the experiment implements the intended mathematics. Validation asks whether that mathematics works in the intended setting. They must not be conflated.

| Test layer | Example acceptance checks |
|---|---|
| Analytic fixtures | Scalar/diagonal cases, exact cost identities, known solutions |
| Mathematical implementation | Shapes, vectorization, units, solver residuals, PSD and rank checks, gradient/adjoint finite differences |
| Numerical edge cases | Singular designs, zero weights, repeated eigenvalues, unstable plants, wraparound, boundary conditions, nonfinite outputs |
| Reference fidelity | Independent calculation of baseline objectives and exact/within-tolerance parity where mathematically appropriate |
| Causality | Changing future/evaluator targets cannot alter past predictions, current decisions or learner state |
| State and resource | No hidden historical cache, all data accesses counted, byte inventory, peak temporary state and empirical CPU |
| Reproducibility | Fixed RNG streams, checkpoint continuation, deterministic tie rules, source/data/dependency manifest |
| Statistical code | Hand-calculated paired examples, effect direction, guard boundaries, constant-vector cases, Holm and missing-run handling |
| Physical control | Actual simulator evaluation, cost/action conventions, initial conditions, actuator bounds, integration/refinement checks |

Use scale-aware numerical tolerances specified on fixtures before reporting. Do not apply one universal absolute tolerance to all matrices; check conditioning and backward error. Use float64 for small control and identification work by default. Use linear solves rather than explicit inverses; symmetrize only to remove numerical roundoff, not to disguise a non-PSD calculation. Log any regularization or fallback. Finite differences must avoid nonsmooth membership/clipping boundaries unless those boundaries are explicitly the subject of the test.

A checkpoint must include everything required for the continuation: model, memory, counter/RNG, regime metadata, optimizer/solver state. Test actual next-step equivalence, not just file readability. If the learner can reload old full checkpoints during training, those are memory resources, not free backups.

**Gate G8:** all validity checks pass; empirical preflight supports the full planned workload. Reserve analysis budget and include previously charged work. A failing test, unavailable dependency, data incompatibility, or resource gate causes a documented stop. Fix code errors before reporting with archived failures; scientific changes require a revised prospective protocol.

### Step 9 — Execute the frozen confirmatory study

Use immutable source/data/config identifiers and a run manifest. Run the complete approved matrix once. Record every attempted and failed run, commands, environment, seeds, raw per-unit outputs, timing and status. Do not change method, simulator, seeds, threshold, metric, or analysis in response to intermediate comparative results. Resource monitoring and validity checking are allowed; outcome-driven tuning is not.

If a material defect is discovered during reporting, preserve affected artifacts, stop, identify scope of invalidation, and obtain a prospective amendment before rerun. Do not silently replace a seed or rerun only unfavorable conditions. Label incomplete studies as incomplete. If exploratory analysis of existing test outcomes generates a new hypothesis, it needs fresh confirmatory conditions.

At completion, independently reconstruct metrics and resource accounting from raw run outputs. Check expected run counts, paired unit structure, exact parameters/data use, all guards, statistical results, and saved-state integrity. Generate figures only from versioned data or clearly labeled analytic examples; record scripts and source table IDs. Never present an illustrative plot as measured data.

## 7. Independent validation and interpretation: steps 10–11

### Step 10 — Independent validation

Test the frozen method, not a newly optimized variant. Distinguish:

| Validation change | What can be claimed if successful |
|---|---|
| New seeds within generator | Randomization robustness in that generator |
| Held-out physical parameters | Generalization within a specified family |
| New recurrence order/horizon | Robustness to those schedule/horizon changes |
| New goal/cost family | Decision-relevant reuse for that family |
| Different dynamics or maintained simulator | Evidence beyond original task distribution |
| Real deployment | Evidence about the measured hardware/sensors and deployment conditions |

If the external setting requires an unavoidable interface adaptation, define it before evaluation and apply it fairly to all references. Record changed information, model class and control constraints. Do not assume a linear LQR bound transfers to saturated nonlinear dynamics. If source access, train/test isolation, solver accuracy or budgets fail, report a blocker, not a scientific negative result.

A single external simulation is not universal generalization. The scope of the paper should track the actual domains tested. Independent reproduction by another investigator is stronger than a second verification script written within the same project; state which was done.

### Step 11 — Interpret, decide, and iterate responsibly

Use this decision matrix rather than automatically returning to architecture development.

| Result | Interpretation | Permitted next step |
|---|---|---|
| Valid, meaningful benefit | Hypothesis supported within the tested setting | Independent replication, mechanism ablation, theory check |
| Small statistically detectable gain | Real effect may lack practical importance | Report magnitude, cost and trade-off; no automatic promotion |
| Wide interval | Inconclusive at available precision | Assess power and whether additional *prospectively* justified data are worth obtaining |
| Mixed prediction and retention | One outcome does not cancel another | Narrow claim, analyze a preidentified discrepancy; do not redefine success |
| Strong simpler baseline wins | Candidate unnecessary in this contract | Close or reformulate question on substantive grounds |
| Invalid implementation or data | No valid performance conclusion | Repair under versioned review, preserve failure |
| Mathematical counterexample | Hypothesis false as stated | Narrow theorem assumptions or abandon general claim |
| External validation fails | Evidence is conditional on original setting | Narrow scope; no endless benchmark substitution |
| Budget/feasibility failure | Design not feasible as authorized | Stop for review, not an algorithm failure |

Require an **iteration memo** before any new candidate experiment: what did we learn, what hypothesis is now distinct, which evidence motivates it, what exactly changes, what remains fixed, which test can falsify it, what is the incremental budget, and why is it worth more than stopping? Record the alternative of no further work. A new hypothesis derived from reporting outcomes cannot be confirmed on those same outcomes. A negative result is not permission for arbitrary hyperparameter sweeps.

Useful diagnostics include acquisition vs forgetting, current and historical costs, parameter sensitivity vs actual function change, matrix spectra and conditioning, route or basis usage vs learned competence, and memory/compute frontier. Distinguish association, intervention and proof. A frozen-state intervention is local evidence, not a full retrained-system causal result.

## 8. Manuscript and reproducibility: step 12

Write around the contribution, not the chronology of coding. A strong paper should make the question, assumptions, intervention, comparator and conclusion apparent early. Include failed primary criteria in the main text when material. Do not claim algorithmic novelty from combining established ingredients or call a mathematical derivation a new theorem without comparison to prior work.

| Contribution route | Evidence required |
|---|---|
| Method | Distinct algorithm, appropriate strong comparisons, identified mechanism, meaningful practical benefit, independent validation commensurate with claim |
| Theory | New nontrivial statement, explicit assumptions, correct proof, examples/counterexamples, comparison to prior theorems |
| Empirical mechanism study | Clear unresolved phenomenon, controlled comparisons, alternative explanations, robust and scoped evidence |
| Negative result | Meaningful prior expectation, strong fair tests, well-defined failure, relevance beyond a single trivial setup |
| Benchmark | Need for benchmark, valid task/data contract, coverage/limitations, informative reference results and reproducibility |
| Technical report | Honest preliminary or bounded evidence, full methods/results and limitations |

Prepare a claim-to-evidence matrix for every substantive assertion. Include exact source commit, experiment, comparator, inferential population, effect size and uncertainty, assumptions, resource conditions, whether exploratory or confirmatory, and unresolved alternatives. If evidence does not support the statement, weaken or remove it. An accepted paper, publication probability, or new theorem must never be inferred from the number of experiments.

Recommended manuscript outline: abstract with scoped result; introduction and precise question; closest related work; mathematical formulation; method or theorem; experiment/data contract; main results and relevant ablations; independent validation; resource analysis; limitations and negative findings; conclusion; proofs and reproducibility appendix. Seek independent academic feedback before another development cycle. Check the venue's current submission and ethics/reproducibility requirements; do not assume every venue uses the same checklist.

## 9. Parallel projects, iteration, and AI-assisted research

Parallelism is useful for comparing *research questions*. It is risky when four projects simultaneously start implementing increasingly complex candidate architectures. For the current options A–D, run only a bounded initial feasibility program in each. Then review them together and select one principal paper (A if the memory gap is real, B as a strong fallback, C/D only if their distinct gaps survive). Do not promise four successful papers.

Use separate repositories or isolated branches/worktrees, separate ledgers, separate seed namespaces and frozen configurations. Share verified **general numerical utilities** (linear solves, Riccati recursion, evaluation, resource monitors, statistics) only through an immutable version and tested interface. Keep problem-specific methods and data isolated. If a shared utility is changed, record provenance and re-verify dependent projects. No agent may train on another project's reserved reporting data or inspect reporting results to tune its own method. Shared *development* findings can improve hypotheses; record the cross-project decision and protect fresh confirmation. Never count shared code, common simulated systems or reused observations as independent replication.

The initial four caps in the accompanying specs are proposed as 1,800 CPU-seconds each, aggregate 7,200, at most two scientific worker processes overall and one numerical thread each. Literature, proof notes, and small coding work can progress in all four workspaces; serialize scientific runs as needed to respect the aggregate limit. A per-project cap does not authorize four parallel CPU-intensive processes. If aggregate monitoring is unavailable, run scientific jobs serially and merge ledgers. Do not reset a ledger when a new Codex conversation starts.

### Division of labor

| Researcher / supervisor | Coding or research collaborator (e.g. Codex) |
|---|---|
| Choose question, assess novelty and relevance, approve gates, understand and verify mathematics | Implement specified fixtures and baselines, run approved tests, organize primary sources, compute diagnostics |
| Approve changes to assumptions, budget and data contract | Report blockers, propose prospective amendments, preserve evidence |
| Judge whether evidence warrants continuation and own scientific claims | Produce reproducible artifacts, summarize alternatives and limitations |
| Review proofs and final manuscript, get academic feedback | Check derivations, citations, consistency and reproducibility; never invent an unseen proof or outcome |

The researcher remains responsible for understanding the mathematics and deciding whether the scientific contribution is justified. AI-generated proof sketches, citations, implementations and results require verification. Agents should not manufacture a novelty gap, run unapproved follow-on sweeps, claim peer review, or turn failed gates into passing ones.

### Cross-project review and continuation

At the end of the first bounded round, each project submits the same brief: narrow question; closest prior art; strongest baseline outcome; exact mathematical finding; whether candidate is needed; resource arithmetic; external pilot status; risks; recommendation (continue / reformulate / defer / stop). Compare scientific clarity, gap credibility, achievable theoretical result, independent validation feasibility and resources, not which pilot happened to have the most favorable score.

Continue a project only after a real new hypothesis and an explicit approval. A useful finding in B may inform A's control metric, but if A starts using it after inspecting B's data, the origin is exploratory; new confirmation is required. Avoid tying every paper to GAUSE, MoE, or neural architectures simply because those were prior investments.

## 10. Templates and checklists

### 10.1 Compact problem brief template

```markdown
# Research problem vX
- Status: proposed / exploratory / frozen / completed
- One-sentence question:
- Why it matters:
- Hypothesis and null/alternative:
- Assumptions and information available at each time:
- Strongest simple and published solution:
- What is already known, with sources:
- Candidate distinction (unverified novelty):
- What would falsify it:
- Primary outcome and resource axes:
- Out of scope:
- Next approved task, budget, and stop condition:
```

### 10.2 Minimal prospective protocol template

```yaml
protocol_version: draft_v1
status: awaiting_review
question: "one falsifiable question"
claim_type: superiority_or_noninferiority_or_mechanism
population: {definition: REQUIRED, inclusion_rule: REQUIRED}
information_contract: {learner: REQUIRED, evaluator_only: REQUIRED}
methods: [candidate, matched_control, strong_baseline]
model_and_optimizer: REQUIRED
resources: {persistent_bytes: REQUIRED, scratch_bytes: REQUIRED, data_budget: REQUIRED, cpu_seconds: REQUIRED, analysis_reserve: REQUIRED}
development: {seed_manifest: REQUIRED, tuning: REQUIRED, early_external_pilot: REQUIRED}
reporting: {seed_manifest: REQUIRED, independent_unit: REQUIRED, nested_replicates: REQUIRED, sample_size_reason: REQUIRED}
primary: {metric: REQUIRED, direction: lower, margin: REQUIRED, aggregation: REQUIRED}
secondary: REQUIRED
inference: {paired: true, confidence: 0.95, multiplicity: REQUIRED}
failures: {numerical: REQUIRED, missing: REQUIRED, guards: REQUIRED}
verification: REQUIRED
source_data_locks: REQUIRED
stopping: REQUIRED
approval: pending
```

Fill the `REQUIRED` fields before treating it as an executable confirmatory protocol. A development experiment can use a smaller version. Record amendment reason, timing, scope and reviewer approval; preserve earlier versions.

### 10.3 Reusable repository layout (logical, not mandatory paperwork)

```text
README.md                  # question, current status, latest scientific decision
AGENTS.md                  # causal/approval/resource rules for collaborators
research/
  question.md              # assumptions and falsifiers
  literature_matrix.md     # closest sources, reading status, overlap
  mathematics.md           # definitions, derivations, proof obligations
  baseline_feasibility.md
  candidate_method.md      # only if justified
  decisions.md             # dated gates, alternatives, failures
  claim_matrix.md
src/                       # learner, system adapter, control, evaluator, analysis
tests/                     # analytic, numerical, causal, resource, statistical fixtures
configs/                   # separate development and proposed reporting configs
protocols/                 # immutable approved protocols and amendments
results/                   # manifests, raw outputs, analysis, figures, resource ledger
manuscript/                # only supported claims, references, reproducibility guide
```

Do not commit secrets, private data, restricted raw inputs, large binary artifacts, or unnecessary personal metadata. Record licenses, acquisition paths, hashes and reproducible steps instead. A user-provided dataset may require separate handling; public GitHub publication requires permission. Use existing approved project branches and avoid overwriting unrelated user changes.

### 10.4 Research readiness checklist

- [ ] Narrow, meaningful and falsifiable question.
- [ ] Closest primary work and a plausible distinct gap; no unsupported novelty claim.
- [ ] Mathematical assumptions and dimensions stated; known math distinguished from new target.
- [ ] Strong simple baseline and resource feasibility established.
- [ ] One candidate intervention with a matched control.
- [ ] Bounded exploratory evidence and early independent-development check.
- [ ] Reporting conditions untouched and protocol frozen prospectively.
- [ ] Numerical, baseline-fidelity, causal, data and resource verification passed.
- [ ] Confirmatory results analyzed at the correct independent unit; all harms retained.
- [ ] Independent validation or an explicit limitation of generalization.
- [ ] Claim matrix, limitations, reproducibility and appropriate publication framing.

### 10.5 Final decision memo template

```markdown
# Gate decision — [project] [stage] [date]
- Status: PASS / FAIL / INCONCLUSIVE / BLOCKED / NOT RUN
- Exact scope authorized and completed:
- Source/version and config manifests:
- Strongest baseline result and uncertainty:
- Candidate or mechanism evidence (if authorized):
- Mathematical findings and unresolved proof obligations:
- Independent validation status:
- Data, resource, or implementation failures:
- Total charged CPU and storage; remaining reserve:
- Claim that is supported:
- Claim that is NOT supported:
- Next proposed question and justification (or reason to stop):
- Required separate approval before new scientific work:
```

Do not use `PASS` for a scientific gate merely because the software executed. “Verification passed; hypothesis failed” is a perfectly legitimate conclusion.

## 11. Sources and further reading

This manual expands the preceding research-lifecycle discussion and the supplied *Control-Relevant Memory and Control-Oriented World Models: A mathematically focused research roadmap*, especially sections 2, 13, 15–17, 23–27 (PDF pages 4, 15, 17–19, 25–29). The roadmap's numerical examples, memory costs, and LQR identities are mathematical foundations, not new experimental findings. This manual proposes more detailed procedures and is not an assertion that a new method is novel.

Selected evidence and methodological references (primary-source entry pages checked during preparation; full novelty and proof review remains part of each project's work):

- [GAUSE Stage 5C](https://github.com/HowardLiYH/GAUSE/blob/ca57925f81a889651db2c3d71b4bc889e4eaf4c6/research/adaptive_modular_gause_stage5c/REPORT.md)
- [GAUSE Stage 6B](https://github.com/HowardLiYH/GAUSE/blob/4de5214f23fd9ad3996d981a5a88b9809d25a837/research/adaptive_modular_gause_stage6b/REPORT.md)
- [GAUSE Stage 7A](https://github.com/HowardLiYH/GAUSE/blob/2ea33c1c5f687131f305f12143e20aaebedec10a/research/adaptive_modular_gause_stage7a_execution/REPORT.md)
- [GAUSE Stage 7B](https://github.com/HowardLiYH/GAUSE/blob/33bab60d718979f0643581278595d54e62d3e1d6/research/adaptive_modular_gause_stage7b_execution/REPORT.md)
- [GAUSE Stage 9A](https://github.com/HowardLiYH/GAUSE/blob/c030fd1febe69e87e31d3a85cf92a84981189884/research/adaptive_modular_gause_stage9a_resolution/REPORT.md)
- [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist): reproducibility, uncertainty, resource disclosure and proof assumptions; use as guidance, not as a substitute for the target venue's current instructions.
- [Agarwal et al., Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264) (2021): uncertainty and reliable evaluation across runs. Reading lead; verify applicability to paired system-level data.
- [Mania, Tu and Recht, Certainty Equivalence is Efficient for Linear Quadratic Control](https://arxiv.org/abs/1902.07826) (2019): control regret and Riccati perturbation foundations.
- [Wagenmaker, Simchowitz and Jamieson, Task-Optimal Exploration in Linear Dynamical Systems](https://proceedings.mlr.press/v139/wagenmaker21a.html) (2021): task-specific system identification and information geometry.

**End of manual.** The lifecycle is a tool for reaching justified decisions sooner, not a requirement to maximize stages, files, or experiments.
