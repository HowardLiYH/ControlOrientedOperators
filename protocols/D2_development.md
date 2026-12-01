# Frozen development contract, v1 — 2026-12-01

Execution sign-off: Codex, within the user's D0–D2 delegation. This is a
development freeze, not supervisor approval or confirmatory preregistration.
Machine-readable choices: configs/development.json. Freeze commit is recorded
in the run manifest before any performance inspection.

Four fixed corners, 32 real coordinates, 200 common transitions per plant,
rank 8, horizon 30, dt=.05. All data are noiseless and fully observed.
Coordinates use cos/sin divided by sqrt(pi), in paired order. The initial
variance is 1/(1+j²) in each coordinate. This is smooth at every finite truncation;
its infinite random-series extension is L², not a smooth field at t=0.
Refinement therefore reports the initial tail and the full expected cost tail,
rather than falsely asserting vanishing field truncation error.

Primary cost: Q=.05 I, Qf=I, R=.005. Secondary: Q=.05(I+4bbᵀ),
Qf=I+4bbᵀ, using the fixed normalized actuator profile. Both were chosen before
outcomes. Costs are discrete quadrature-defined objectives, not exact continuous
time integrals. State unit and time are nondimensional; cost is reported in
these discrete quadratic units, effort as dt*sum(u²).

Baselines: exact oracle; bounded two-parameter physical nonlinear least squares;
full independent 2x2 modal-block OLS with an estimated 2-vector input per block
(96 parameters); low-frequency dense reduced OLS; training-snapshot POD plus
dense reduced OLS; classical discrete infinite-horizon square-root balanced
truncation of the fitted full model with output CᵀC=Q; zero control. Balanced
coordinates are biorthogonal (trial T, test S, ST=I), use Qr=TᵀQT and
lift gains as Kr S. Do not mislabel this as orthogonal projection or a certified
finite-horizon control reduction. Its stable/minimal reachable subspace and
Lyapunov residuals must be checked. No regularization tuning: SVD OLS rcond=1e-12.

D-ReducedPrediction exactly equals D-LowFreq because fixed coordinates,
parameterization, data and loss coincide. Report the alias, test equivalence,
and never count it as independent empirical evidence or charge a second fit.
POD uses current-state snapshots only, without outcome-driven centering/rank
changes. Every controller sees the same full state; count projection costs.

Learners receive read-only X,U,Y training arrays, known actuator and mode law
when eligible, declared dt and costs. They receive no true physical coefficients,
held-out starts, future fields or true-plant queries. Fitting is a separate CLI
process from generation/evaluation. Data access is architectural isolation,
not adversarial OS sandbox security. Evaluation operates on true full matrices.

Evaluation: exact expected cost via second moments under the fixed initial law,
plus 64 paired held-out starts per fixed plant for raw trajectories and costs.
These are nested development cases, not 256 independent plant replicates.
No significance testing or confirmatory intervals. Preserve all outcomes and
failures. Record actual fit/planning CPU, process RSS, model/basis/gain bytes,
teacher and training arrays, observation count, solves, and scratch estimates.

Numerical gates precede baseline fitting: Fourier/complex/forcing signs, phase,
Parseval, single mode, augmented exponential; central finite-difference MOL with
DOP853 on grids 64,128,256,512 and independent integration tolerances; at least
3x spatial-error reduction on the final refinement, final relative error <=.002,
time sensitivity <=1e-8. Exact algebra residuals <=1e-9, shared modes <=1e-8.
Expected optimal cost M16 vs M32 and M64 must differ by <=1%; explicitly report
uncontrolled tail (modes >8). Refinement is verification, never external validation.

Profile a representative fixture before fitting. Require charged CPU + twice
projected remaining numerical work + 300 <=1800. Use one worker/thread and the
portfolio lock. All attempts append to the ledger. Process cap 2GiB; planned
numerical scratch 128MiB. The 120-second routine allowance is distinct from
metered Python scientific work. No application-specific deployment restriction
has been justified: measure full planning cost instead of inventing a ceiling.

External check: pinned ControlGym CDR class through its standard package API,
32 grid states/observations, eight inputs, no observation/process noise, original
discrete kick input and native Q=I,R=I stage reward, zero terminal cost, original
positive reaction constant. Full-state feedback uses info['state'] because step
returns a pre-transition observation. 20x10 native-reset training transitions,
four separate native evaluation resets, dense OLS and POD8 OLS versus native
model finite-horizon LQR and zero control. Test transition/reward timing and
reset determinism first. Full-model coefficients are evaluator-only. This is a
custom development interface check, never an official benchmark score or
confirmation. Dependency installation bounded to available CPU-only wheels;
no source build, no RL training, no alternative environment if the gate fails.

Decision preference: .05 normalized excess cost is descriptive engineering
headroom, not a statistical threshold. Cheap adequate physics/full/classical
solutions falsify the necessity of new operator learning in this contract.
Only propose D3/D4 if a distinct gap survives; never execute them here.
