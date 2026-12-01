# Option D — Control-Relevant Operator Learning for Advection–Diffusion Systems

**Implementation specification and research contract**  
Suggested repository: `ControlOrientedOperators` · Version 1.0 · 1 December 2026  
Status: proposed, no new experiments performed by this document  
Companion: [Research Lifecycle](00_RESEARCH_LIFECYCLE.md) · [Codex launch prompt](PROMPT_D.md)

## 0. Executive decision and scope

This option directly develops the scientific-machine-learning/PDE component of the doctoral proposal. It has the highest long-term operator-learning relevance but should not begin as a large neural PDE project. Start with an analytically tractable controlled PDE, classical spectral identification and strong model-reduction baselines. The precise first question is whether the allocation of a limited reduced dynamics representation should depend on downstream control rather than prediction energy alone.

**Research question:** Under a justified reduced-model or data/compute constraint, which spatial modes of a controlled transport–diffusion system must be represented accurately to preserve finite-horizon closed-loop performance, and can a data-estimated control metric identify those modes more usefully than conventional reduction criteria?

**Potential contribution:** a scoped control-relevant spectral/operator approximation criterion, with analysis linking omitted modes, model error, actuator/cost geometry and realized control degradation, plus a controlled independent PDE benchmark. Classical goal-oriented reduction, balanced truncation, spectral methods, and neural operators already exist; no novelty is established merely by combining them.

**Start now with D0–D2 only:** literature, PDE and control derivations, verified reference solvers, classical identification/reduction and bounded development-only experiments (including a maintained benchmark interface check). The candidate goal-aware mode selection in D3 is conditional. A matched control-weighted loss in a fixed reduced operator class is an alternative research direction, not a simultaneous additional mechanism. D4 reporting and neural operators require separate approval. Initial cap 1,800 CPU-seconds; CPU only. If an exact/modal or physical-parameter estimator solves the problem cheaply, recommend stopping or narrowing rather than introducing FNO by default.

Source basis: roadmap sections 21–22 (PDF pp. 23–24), 18–19 (pp. 20–21), 24–27 (pp. 26–29). The supplied roadmap proposes finite-dimensional work before large PDE systems. The development constants below are provisional extensions, not measured findings.

## 1. Scientific contract and hypotheses

| Aspect | First study |
|---|---|
| PDE | One-dimensional linear advection–diffusion with periodic boundaries and known actuator shape |
| State | Full field observations, initially represented in a verified real Fourier basis |
| Unknown dynamics | Advection and diffusion coefficients unknown to learner; exact modal law known as a strong physical baseline |
| Control | Scalar, piecewise-constant forcing; finite-horizon quadratic objective; unconstrained analytic study first |
| Model class | Fixed reduced modal budget; same retained dimension and parameterization for matched learned operator arms |
| Data | Common exogenous field/action/successor trajectories, no privileged future simulator queries during fitting |
| Primary outcome | Realized full-order closed-loop cost, plus actual reduced-model compute and memory |
| Excluded | General Navier–Stokes, complex geometry, autonomous perception, nonlinear neural operators, end-to-end RL, robust safety guarantees, continual-memory mechanism from A |

- H-D1: a reduced representation selected purely by low frequency or field energy may omit modes important for a specified control objective.
- H-D2: a data-estimated control-sensitive criterion can identify a useful reduced representation or operator approximation under equal reduced dimension and observation resources.
- H-D3 (conditional): the resulting method has a practically useful cost or efficiency advantage over appropriate classical spectral/goal-oriented reduction and prediction-oriented learned models on a distinct PDE environment.

**Falsifiers:** exact/modal parameter identification is inexpensive and dominates; conventional balanced/goal-oriented reduction already solves the proposed problem; the control-sensitive metric provides no meaningful difference in retained modes or actual cost; the advantage exists only for a contrived cost chosen to favor high-frequency modes; full-order planning fits the proposed deployment budget; no credible data/compute restriction or novel result remains. Mean-zero conditions, controllability, boundary conditions and solver accuracy must be verified. A cheap exact PDE is not a problem that requires machine learning.

## 2. D0 — Closest literature and classical controls

| Primary source / reading lead | Required review |
|---|---|
| [Kärcher & Grepl, A Posteriori Error Estimation for Reduced Order Solutions of Parametrized Parabolic Optimal Control Problems, ESAIM M2AN 2014](https://doi.org/10.1051/m2an/2014012) | Certified reduced-order control and cost-error bounds; what does a proposed learned operator add? |
| [Grepl & Patera, A posteriori error bounds for reduced-basis approximations of parametrized parabolic PDEs, 2005](https://doi.org/10.1051/m2an:2005006) | Parabolic reduced bases and error estimation, distinct from control-specific cost. |
| Classical balanced truncation, proper orthogonal decomposition (POD), goal-oriented model reduction, adjoint methods | Read primary/tutorial sources; compare stable LTI state/output reduction, controllability and observability gramians, finite vs infinite horizon. Do not confuse their guarantees. |
| [Mania, Tu & Recht, Certainty Equivalence is Efficient for Linear Quadratic Control, 2019](https://arxiv.org/abs/1902.07826), [Wagenmaker et al., Task-Optimal Exploration, 2021](https://proceedings.mlr.press/v139/wagenmaker21a.html) | Model error to control gap and task geometry; distinguish finite-dimensional truncation and approximation of infinite-dimensional dynamics. |
| [Li et al., Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895), [Neural Operator: Learning Maps Between Function Spaces](https://jmlr.org/papers/v24/21-1524.html) | Operator parameterization and discretization generalization; later only if classical identified reduced operators are inadequate. Reading leads from the PhD proposal; verify version and exact assumptions. |
| [Zhang et al., ControlGym, L4DC 2024](https://proceedings.mlr.press/v242/zhang24b.html) | Maintained industrial and PDE control problems; inspect the convection–diffusion–reaction environment, state/action interface and solver. |
| [Bhan et al., PDE Control Gym, L4DC 2024](https://proceedings.mlr.press/v242/bhan24a.html) | Boundary-controlled PDE benchmark, separate from distributed forcing. Candidate later external family only if contract appropriate. |

Search for learned control-oriented reduced-order models, empirical balanced truncation, LQR model reduction, operator inference, task-aware Galerkin projection, control-relevant neural operators, adjoint-weighted residual learning, data-driven PDE identification, and control-cost error bounds for reduced models. Review current work and references of the closest papers. Check whether known results assume exact full operators, access to adjoints, known PDE coefficients, open-loop optimization, or finite vs infinite horizon. Do not claim an existing control-sensitive reduction idea is novel merely because parameters are learned.

Initial publisher pages/abstracts and benchmark documentation have been screened during planning. The full novelty audit, exact theorem comparison and simulator/source pin are part of D0; do not treat the references as a proof of novelty or a verified runnable baseline.

## 3. D1 — Mathematical formulation and reference solver

### 3.1 Periodic controlled PDE and Fourier modes

On $\xi\in[0,2\pi]$, with periodic boundary conditions,

$$\partial_t y+c\,\partial_\xi y=\nu\,\partial_{\xi\xi}y+b(\xi)u(t),\qquad \nu>0.$$

Here $c$ is advection speed, $\nu$ diffusivity, $b$ known spatial actuator profile, and $u$ scalar control. State $y(\cdot,t)$ is a real field. Use a mean-zero initial field and a mean-zero actuator for the first pilot; the zero Fourier mode is then an invariant zero in exact arithmetic. Check this rather than assuming all modes decay. If mean mode is included later, explicitly model/control it.

Expand $y=\sum_{j\in\mathbb Z}a_j(t)e^{ij\xi}$ with conjugate symmetry $a_{-j}=\bar a_j$. The Fourier coefficients satisfy

$$\dot a_j=\alpha_j a_j+b_j u,\qquad \alpha_j=-\nu j^2-i c j.$$

With zero-order-hold constant $u$ over interval $\Delta$,

$$a_j(t+\Delta)=e^{\alpha_j\Delta}a_j(t)+b_j\frac{e^{\alpha_j\Delta}-1}{\alpha_j}u,$$

using the limit $\Delta$ at $\alpha_j=0$. Evaluate the integral factor stably (`expm1` or augmented matrix exponential) for small arguments. Advection changes phase; diffusion multiplies amplitude by $e^{-\nu j^2\Delta}$. Neither decay nor mode energy alone identifies downstream importance.

Use a real orthonormal sine/cosine basis $\cos(j\xi)/\sqrt\pi,\sin(j\xi)/\sqrt\pi$ for $j=1,\ldots,M$, stored in paired order. For real pair $q_j=(a_j^c,a_j^s)^\top$ the continuous block is

$$\dot q_j=C_jq_j+\beta_j u,\quad C_j=\begin{pmatrix}-\nu j^2&-cj\\cj&-\nu j^2\end{pmatrix},$$

where $\beta_j$ contains the real orthonormal coefficients of $b$. The sign follows from differentiating cos and sin; verify against complex convention. Exact discrete pair:

$$A_j=e^{C_j\Delta},\quad B_j=\int_0^\Delta e^{C_j s}\beta_j\,ds.$$

Use real block diagonal $A_M$, stacked $B_M$, state $a\in\mathbb R^{2M}$. Parseval gives $\|y\|_{L^2}^2=\|a\|_2^2$ for the retained orthonormal modes. If using FFT grid arrays, document normalization and map to this coefficient convention. Use enough grid points to avoid aliasing in the reference field/actuator; do not conflate complex coefficients with real states.

### 3.2 Finite-horizon control and reduction

Choose fixed cost

$$J=E\left[\sum_{t=0}^{H-1}(a_t^\top Q a_t+R u_t^2)+a_H^\top Q_f a_H\right],\quad Q,Q_f\succeq0,R>0.$$

For continuous integral interpretation, stage weights may include $\Delta$; specify convention and use it consistently. On exact discrete finite-dimensional dynamics use signed gain $u_t=K_t a_t$. Derive Riccati recursion:

$$P_H=Q_f,\quad M_t=R+B^\top P_{t+1}B,\quad K_t=-M_t^{-1}B^\top P_{t+1}A,$$
$$P_t=Q+K_t^\top R K_t+(A+BK_t)^\top P_{t+1}(A+BK_t).$$

For an orthonormal reduced basis $V\in\mathbb R^{2M\times r}$, use $z=V^\top a$ and reduced operator $(A_R,B_R)$, estimated from allowed data or projected classical model; $Q_R=V^\top Q V,Q_{f,R}=V^\top Q_f V$. Synthesize $K_{R,t}$ and lift full-state feedback $K_{R,t}V^\top$. Evaluate **on the full reference dynamics** or independently maintained full solver. Report information about full-state observation/projection cost; full-state access is common, not a claim of sparse sensing. A reduced controller's nominal cost is not its actual full-order cost.

For full finite LTI evaluator, exact regret identity:

$$J(K)-J(K^*)=\sum_t\operatorname{tr}[(K_t-K_t^*)^\top M_t^*(K_t-K_t^*)X_t^K],$$
$$X_{t+1}^K=(A_M+B_MK_t)X_t^K(A_M+B_MK_t)^\top+W,$$

under zero-mean independent noise, common initial second moment and unconstrained feedback. The evaluator-only full reference can compute exact moments. A high-resolution approximation is not the infinite-dimensional exact cost; establish convergence of the selected reference over the test range and quantify residual discretization error.

### 3.3 Control relevance, reachability, observability and time coupling

Finite-horizon reachability Gramian

$$W_c(H)=\sum_{\ell=0}^{H-1}A^\ell BB^\top(A^\ell)^\top.$$

With cost output $C_q^\top C_q=Q$, open-loop cost/observability Gramian $W_o(H)=\sum_{\ell=0}^{H-1}(A^\ell)^\top Q A^\ell$. Neither alone equals the closed-loop control sensitivity. $b_j=0$ implies no direct forcing of that modal block in the diagonal PDE, but $b_j\ne0$ does not guarantee full multimode controllability (scalar input and shared eigenvalues matter). Check controllability numerically with scale-aware rank/Gramian diagnostics. Balanced truncation requires appropriate stable dynamics for standard infinite-horizon Lyapunov gramians; mean-zero $\nu>0$ makes open-loop modes stable, but fitted models may not be. Do not assume an output approximation bound is an LQR performance bound.

For fixed planned actions, local rollout residual $e_{t+1}$ gives $\Delta a_H\approx\sum_j\Phi(H,j+1)e_{j+1}$ with state Jacobian products $\Phi$. The terminal weighted error has cross-time terms; a sum of independently weighted one-step losses is not generally equal. Shared scalar input can create correlations across modes even with independent initial coefficients; do not assume diagonal feedback state moments. With feedback, altered actions must be included. Prove any claimed approximation under exact conditions.

### 3.4 Mandatory reference/analytic fixtures

- Single Fourier mode, zero action: check amplitude and phase against exact solution for both signs of $c$ and small/large $\nu$.
- Constant action: check zero-order-hold block and small-$\alpha\Delta$ limit against independent augmented matrix exponential or high-accuracy integration.
- Real/complex coefficient conversion, conjugate symmetry, Parseval, mean-zero invariance and actuator normalization.
- Compare spectral reference with independent method-of-lines discretization (periodic central spatial differences or spectral derivative verification; pin stable solver and tolerances); grid/time refinement is a numerical verification, not independent scientific benchmark validation.
- Verify finite-horizon LQR by completing square/stacked optimization, full vs reduced coordinate transforms, lifted controller evaluation, exact moment cost vs independent trajectory average.
- Verify projection errors and all resource counts before any neural fit.

## 4. D2 — Baseline-first development study

### 4.1 Reproducible development defaults

| Setting | Initial proposal (development only) |
|---|---|
| Domain/reference | Periodic $[0,2\pi]$, $M_{ref}=16$ pairs (32 real coordinates); verify with $M=32$ and adequate spatial grid (e.g. 128 or 256 points). |
| Time | $\Delta=.05$; finite control horizon $H=30$ |
| Plants | Four development parameter settings spanning $c\in[.5,1.5],\nu\in[.02,.10]$; e.g. corners (.5,.02),(.5,.1),(1.5,.02),(1.5,.1). These are fixed design points, not independent random population replicates. |
| Actuator | Fixed known mean-zero smooth profile with multiple Fourier modes, e.g. real cosine coefficients proportional to $1/(1+j^2)$ for $j=1..8$, other entries zero, normalized to unit $L^2$; specify profile before evaluating methods. |
| Data | 20 reset segments × 10 transitions per plant, exogenous iid Uniform[-1,1] piecewise-constant inputs; initial real coefficients independent normal with variance $(1+j^2)^{-1}$, fixed distribution across methods; no future states to learner. |
| Noise | Noiseless engineering check; optional one declared process-noise development condition with known variance schedule and common disturbance tapes. Distinguish process and measurement noise; don't reuse an errors-in-variables OLS guarantee. |
| Reduced dimension | 8 real coordinates (4 full sine/cos pairs) initially; 4 or 16 as small predeclared feasibility capacity checks only if necessary. Keep pair symmetry for modal methods. |
| Cost | Primary $Q=\Delta I,Q_f=I,R=.1\Delta$; secondary declared spatially weighted cost $Q=\Delta(I+\eta\ell\ell^\top)$ with normalized fixed sensor/profile $\ell$ and fixed $\eta$ (e.g. 4), terminal analogue; do not choose cost according to candidate benefit. |
| Development seeds | 410101–410104 for paired tapes (one per fixed parameter setting); separate child domains for resets, actions, noise, held-out starts. |
| Reporting | Reserve 411xxx for fresh independent parameter draws and 412xxx for external; no reporting generation until approved. |

The physical form is intentionally simple. Use exactly the same field and action trajectories for all learners. The true coefficients, full solver and future evaluation trajectories are evaluator-only. A physics baseline may know the functional form and actuator, but must estimate unknown coefficients from the permitted training observations; give that prior information equally to any eligible physics-aware candidate. If true $c,\nu$ supplied in a later conditional-operator study, include exact/modal solver as a deployable reference, not an oracle. Do not manufacture a favorable control-cost profile by inspecting candidate outcomes.

For refinement, generate smooth initial fields and actuator consistently across truncations; compare on common low modes and report the omitted tail/total cost. A 32-state exact truncation is not automatically a high-resolution truth for arbitrary data. Declare numerical acceptance on fixtures and reference-domain refinement before comparing methods (e.g. relative error <=1e-8 for shared exact modal updates in float64, and a prospectively justified tolerance on full-order cost/tail across spatial refinements; if convergence inadequate, stop and correct numerical contract).

### 4.2 Required baseline arms

| ID | Method | Purpose |
|---|---|---|
| D-FullTrue | Exact full modal reference using true coefficients | Evaluator-only cost/solver reference |
| D-PhysicsID | Fit unknown $(c,\nu)$ in known Fourier evolution from common data (bounded least squares on state transitions using exact discrete law) | Extremely strong two-parameter classical estimator; if it suffices, no learned operator is needed |
| D-FullID | Full data-fitted spectral block or full linear dynamics reference with declared regularization | Strong data-driven teacher; count parameters and cost |
| D-LowFreq | Keep first four mode pairs, identify reduced operator by same regression | Conventional spectral truncation |
| D-POD | Energy-optimal POD from allowed training snapshots (8 real dimensions) and reduced operator fit | Conventional energy-based reduction, same data; count basis storage |
| D-Balanced / goal-oriented reference | Appropriate classical control-relevant reduction using the fitted full model, not oracle truth | Strong published/conventional comparison; implement exact variant/assumptions and label any finite-horizon adaptation |
| D-ReducedPrediction | A fixed reduced coordinate operator fitted by ordinary one-step prediction objective, with common parameterization | Matched learning baseline for any later task-aware reduced method |
| D-Zero / full estimated controller | Zero control or full fitted model LQR | Headroom and necessity of reduction; zero control descriptive, full feasible model essential |

Use stable linear solves; for physics fit constrain $\nu>0$ and bound the parameter range by declared prior, not the hidden actual parameter. Minimize exact discrete prediction residual including input integral, avoid extracting phase with unhandled wrapping/aliasing. For chosen $\Delta$ and low modes phase may be identifiable; analyze ambiguities at other settings. Full-block vs full dense model are different capacity/prior classes; specify which used and compare the strong appropriate reference, not just an expensive intentionally weak model. If multiple reference optimizations are necessary, prospectively cap solver calls and comparable tuning (e.g. at most 100 objective evaluations per development fit with logged deterministic starts). Report actual performance for all arms possible within cap. If a classical reference is incompatible or a needed source unavailable, stop before claiming candidate superiority, not silently drop it.

Baseline feasibility should answer: does physics identification from 200 transitions already reach close to full-reference control? Does reduction actually save significant planning work? Does ordinary spectral/POD or classical balanced reduction already retain sufficient control-relevant directions? Does reduced model prediction error correlate with true realized cost? If full physics model is cheap and matches the deployment requirement, conclude that a complex neural operator is unnecessary for this PDE. A harder PDE may be worth a separately justified research question, not an automatic substitution.

### 4.3 Early maintained PDE benchmark pilot

Use the [ControlGym paper and package](https://proceedings.mlr.press/v242/zhang24b.html) as the first external lead; the paper lists a linear `convection_diffusion_reaction` environment. Verify actual code/API, solver, grid, input supports, dynamics, time step, state/observation access, reset, reward/cost, scaling, license and version before use. A system generated by a second in-house solver verifies numerics but is not independent problem validation. ControlGym is a separate maintained benchmark; do not claim it has identical periodic PDE/actuator/cost. For this first bounded pilot, use a small supported state dimension and common full-state/action interface if possible; check reference solver/physical stability, baseline model fit, lifted feedback evaluation and compute feasibility on development-only resets. Do not run PPO, SAC or full neural training. Reserve fresh external settings for future reporting. If full state, compatible cost or CPU interface cannot be verified, report exact BLOCKED status and request review; PDEControlGym's boundary-control problem is a potential *different* contract, not an automatic drop-in replacement. Do not claim official leaderboard scores for custom cost/reset adaptation.

### 4.4 Prospective pilot decision preferences (freeze before running)

For the finite spectral reference use normalized excess cost relative to a positive oracle scale $\max(J^*,10^{-8})$ (also report absolute cost). A provisional .05 normalized cost-unit difference is a useful engineering headroom target. Establish an application-motivated planning/memory restriction and measure full-order computation; if the full physical parameter estimator and controller already satisfy the control and resource targets, stop rather than replace them with learning. If low-frequency, POD or classical control-relevant reduction is adequate, do not implement the candidate mode criterion unless a precise distinct theoretical question remains. Only proceed if a residual reduction/data problem is measurable and the estimated metric has a plausible connection to actual full-order cost, not simply to the oracle cost. Freeze practical preferences and failure/refinement tolerances before pilot outcomes; the eventual reporting margins are separately reviewed.

## 5. Conditional D3 — One candidate control-sensitive spectral reduction

Do not implement before D0–D2 establish a credible gap and receive approval. Select one intervention, not both mode selection and loss weighting. For the first candidate, focus on **mode-pair selection at fixed reduced dimension**, followed by the same ordinary reduced-operator identification and controller synthesis as low-frequency/energy controls. This makes the intervention identifiable. It is a reduced linear operator investigation; later neural-operator work is optional and requires a demonstrated reason.

Use the full **data-fitted** reference plant $\tilde A,\tilde B$ (not evaluator truth), and its finite-horizon optimal gain $\tilde K_t$, Bellman action matrix $\tilde M_t$, and second moment $\tilde X_t$ under that estimated optimum and common declared initial/noise law. For selected complete mode-pair set $S$ with orthogonal projector $P_S$, consider the projected full gain $\tilde K_tP_S$. A computable local/frozen-occupancy surrogate of control loss from discarding modes is

$$\mathcal E(S)=\sum_t\operatorname{tr}\big[(\tilde K_tP_S-\tilde K_t)^\top\tilde M_t(\tilde K_tP_S-\tilde K_t)\tilde X_t\big].$$

It follows from the exact finite-horizon performance identity **with the occupancy frozen** to the estimated full optimal controller. Actual projected-gain cost uses its own state moments; the eventual reduced controller is re-synthesized and differs from projected full gain. Neither the surrogate nor its minimizer is an exact full-order performance guarantee. Off-diagonal terms in $\tilde X_t$ matter; do not replace the score by independent mode energies without justification.

If $\Pi_j$ projects a sine/cos pair, $I-P_S=\sum_{j\notin S}\Pi_j$. Expand the surrogate into a quadratic set objective with cross terms between dropped pairs. If $\tilde X_t$ is block diagonal in those pair coordinates, the cross terms vanish and the individual contribution of pair $j$ is

$$s_j=\sum_t\operatorname{tr}[\Pi_j\tilde K_t^\top\tilde M_t\tilde K_t\Pi_j\tilde X_t].$$

In that restricted case keeping the largest scores minimizes this surrogate at fixed number of pairs. Otherwise use an explicitly defined greedy addition minimizing the full remaining surrogate, with deterministic tie-breaking; no general optimality claim. For a very small fixture enumerate all subsets as a diagnostic and compare to the greedy score. Count every subset evaluation and reference-model fitting cost. Compare to a classical goal-oriented/balanced method using the same fitted full model. A more expensive direct reduced-controller selection minimizing estimated full-plant closed-loop cost is another strong comparator if computationally feasible; label it as estimated reference, not true oracle training.

For each chosen basis/mode set, fit the same reduced linear model to projected current training data, e.g. ridge on $[z_t;u_t]$ and $z_{t+1}$. Use identical dimension, optimizer, data and allowed prior. Derive projected costs and lifted feedback. Evaluate actual full reference cost, not only $\mathcal E$. Keep measured full teacher costs and data access visible; if it is affordable for deployment, compare it honestly. No candidate-specific favorable action data or goal selection.

```text
fit full reference dynamics from allowed data
compute reference LQR and moments on estimated plant only
choose a fixed rank-r representation by declared criterion
fit the same reduced operator on projected common data
synthesize controller in reduced coordinates
lift action map and evaluate on full true simulator (evaluator only)
report actual field, cost, constraints and resource use
```

**Alternative, only if a fixed-space operator misspecification gap survives and mode selection is not the question:** hold $V$ fixed and compare a data-estimated control-weighted reduced-operator fit against a prediction-weighted fit in exactly the same restricted class. Do not run both interventions together. Option B provides mathematical projection tools; using them here requires a new PDE-specific question and shared-code provenance, not independent novelty by rebranding.

### 5.1 Theoretical proof obligations

A potential new result could bound the difference between surrogate ranking and actual full-order control regret under mode truncation, finite-data estimated operators, and the occupancy deviation induced by reduced feedback. Or derive a computable bound for a specified reduced class linking error tail, actuation, cost and finite horizon. The frozen-occupancy identity and additive special case above are starting mathematics, not a new theorem. To make it substantive, derive error terms with explicit norms, stability/regularity assumptions and data estimation; compare against established goal-oriented reduced-basis theory. Include cases where a high-energy uncontrollable mode should not be prioritized for control, and cases where scalar actuation/feedback couples modes. Show convergence or bounds as spatial reference resolution increases; do not claim an infinite-dimensional guarantee from one finite truncation. Verify effect of boundary conditions and discretization assumptions before extending. No global safety guarantee from finite cost or a small spectral tail.

## 6. Conditional D4 — Prospective reporting and independent validation (not authorized)

After a positive D3 feasibility review, lock one comparison family: proposed goal-sensitive representation vs low-frequency/POD under matched reduced dimension and learning rule, plus strong applicable classical control-relevant reduction and full physics identifier (budget-unmatched where appropriate). Specify if claim is lower cost at fixed dimension or comparable cost with measured computation/memory saving; these require different decision criteria. Freeze reference grid/truncation, time step, actuator profile, unknown-parameter family, goal family, rank, teacher fit, solver, data, cost and failure rules. Independent units are independently sampled parameter/plant instances, not time steps or modes. Determine sample size from pilot variance and meaningful effect; pair all methods on initial-state/noise/data tapes. Report both absolute realized cost and, where exact finite reference appropriate, normalized excess cost with predeclared positive scale. For external system use named reference cost; do not assume global optimality. Set practical margin before reporting (e.g. .05 normalized cost units or a justified noninferiority margin with compute saving); use paired intervals and adjusted formal tests if multiple. Guard worst-goal harms, divergence and control effort with declared tolerances. Report all failed solver/constraint cases and resource overhead.

Secondary outcomes: field one-step and rollout relative error (fixed scale and handling near zero), modewise error, energy/invariant drift, actuator effort, control cost and high-resolution sensitivity, reduced dimension, trainable and persistent parameters, identification and planning CPU, actual controller latency. An apparent gain in surrogate loss or low-frequency MSE alone does not establish the claim. Evaluate a pinned independent maintained PDE benchmark with frozen method/interface adaptation specified before held-out outcomes; do not present the same periodic generator with new seeds as external validation. No automatic new PDE family, 2D CFD, arbitrary geometry, or neural operator training follows the study.

Neural FNO/DeepONet/graph operator development is justified only if a classical identified reduced operator cannot meet a *documented* task (e.g. parametric or nonlinear operator generalization at relevant scale), the proposal survives new literature and resource review, and a new controlled protocol is approved. Do not add neural machinery simply because this option contains the word “operator.”

## 7. Repository and verification

```text
ControlOrientedOperators/
  README.md, AGENTS.md, pyproject.toml, requirements.lock
  research/{question,prior_art,mathematics,baseline_feasibility,decisions}.md
  src/coo/{fourier,pde_reference,fd_reference,identification,reduction,lqr,metrics,runner,resource}.py
  tests/{test_modes,test_parseval,test_reference_convergence,test_reduction,test_lqr,test_causality,test_budget,test_stats}.py
  configs/development.yaml
  protocols/{D2_development,D4_proposal}.md
  results/D2/{manifest.json,raw.csv,summary.json,resource_ledger.jsonl,figures/}
```

CPU-only NumPy/SciPy, float64; no large tensor framework required initially. Pin versions/BLAS and maintained simulator source if used. Implement `ReferencePlant.step(field_or_modes,u)` and read-only evaluator separate from `fit(transitions)`. Use explicit real orthonormal basis map, no hidden access to exact coefficients or evaluator trajectories. Verify source/license before using external code. Tests: real/complex signs, exact modal update and small argument behavior, mean/Parseval, forcing normalization, convergence against independent integration, reference cost, stable solves, reduction coordinate and lifted-gain checks, Gramian assumptions, time coupling, singular/noisy regression, held-out isolation, seed/checkpoint continuation, all CPU/data/byte counters. For well-conditioned float64 fixtures aim ~1e-9 relative residual or justified scale-aware tolerance. Do not set arbitrary tolerances for a nonconverged discretization. Any scientific change to reference solver or cost needs prospective revision and logged reason.

Required outputs: targeted prior-art matrix, PDE/Riccati derivations, numerical convergence tables, physical-parameter and full/reduced baseline results, data/compute/model complexity, external benchmark interface/development result or blocker, conclusion on whether learning is needed. Figures: analytic modal damping and phase, field snapshots and convergence error, true closed-loop cost and control effort versus dimension, estimated reachability/cost or mode scores (clearly diagnostic), compute vs accuracy, external pilot traces if performed. All charts from raw data or labeled analytic calculation; no fabricated training results.

## 8. Initial go/no-go gate

- [ ] Relevant classical reduction and control-oriented operator prior art compared; exact gap remains plausible or explicitly rejected.
- [ ] Analytic reference and independent numerical verification pass, including mode conventions and full-order cost convergence.
- [ ] Physics identification, full model, low-frequency, POD and an applicable classical control-aware reference compared (or exact blocker documented).
- [ ] A genuine reduced-model/data/compute limitation remains after strong classical methods, or no-go reported.
- [ ] Early maintained external PDE interface and small development check completed or blocked explicitly.
- [ ] One candidate/theory question proposed for separate review only if warranted; no automatic neural operator or benchmark expansion.

## 9. Shared startup execution and stop contract

When supplied with `PROMPT_D.md` as a directive, this file authorizes only D0–D2 bounded work: literature, analytic and numerical fixtures, baseline fits, and a small external-development/interface check. Initial **1,800 CPU-seconds** includes all failed scientific runs, tests, analysis and declared routine allowance (e.g. 120 s), reserve 300 for verification/report. One scientific worker for D, one numerical thread, at most two simultaneous scientific workers across A–D; serialize if aggregate monitoring unavailable. CPU-only and no paid services. Proposed process RSS cap 2 GiB and numerical scratch cap 128 MiB for this small PDE pilot, distinct from learner state and solver reference arrays; measure actual work. Profile and stop if projected cost plus reserve exceeds cap. No ledger reset; later reporting allocation (e.g. 7,200 CPU-seconds) requires separate approval. Do not thin accuracy checks or remove classical controls to fit.

Follow [the lifecycle](00_RESEARCH_LIFECYCLE.md). Keep GAUSE archived and D isolated from A/B/C candidate code and reserved evaluation data; share only verified immutable general solvers with attribution. Deliver exact paths, reproducibility commands, manifests and stop decision. Commit to approved workspace; push to remote only with explicit repository and publication approval. No D3 candidate training, D4 reporting, FNO, large PDE benchmark, GPU or broad research extension without review.
