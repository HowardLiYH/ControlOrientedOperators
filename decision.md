# Gate decision — Option D, D0–D2 — 1 December 2026

**Recommendation: STOP this initial formulation and return for scientific
review.** Status: COMPLETE feasibility package; numerical verification PASS;
the need for a new control-relevant operator-learning method is NOT SUPPORTED
in the tested contract. This is a useful negative feasibility result, not a
claim that all PDE/operator research is unpromising.

Scope completed: targeted primary-literature audit; PDE, ZOH, LQR, reduction,
Gramian and cross-time derivations; exact spectral and independent MOL
verification; four fixed development plants, two fixed costs, common tapes,
physical/full/classical reduced baselines; pinned native ControlGym development
check; complete raw evidence, figures, failures and resource accounting.

The strongest simple reference, **PhysicsID**, recovered c and nu to floating
precision from 200 transitions per plant, with 21–24 residual calls and
4.103–7.038 ms fit CPU. Its actual full-plant costs match the exact finite
oracle (1.419389617262–3.176617982491 quadratic cost units). Full block OLS
also matches the oracle and fits in .360–.453 ms. Full LQR synthesis takes
.679–.834 ms here; actual expanded model/gain state is about 16 KiB. No
application restriction has been established that makes these references
infeasible.

Reduced models differ, but no useful headroom remains relative to the frozen
.05 normalized-cost preference. Across all eight plant/cost cases, worst
excess is .00050931135 for LowFreq, .00122438753 for POD, and .00044408766
for classical balancing. LowFreq and ReducedPrediction coincide exactly.
POD's energy objective and control performance can disagree; this is known
and does not establish a new method. No candidate criterion was fitted.

The external ControlGym check passed after documented dependency repairs.
Full dense OLS matched its true-model controller on all four native development
resets. POD8 incurred 1.6625–1.6944% excess. The native problem uses discrete
kick actuators, a reaction term, full grid state and different cost units;
we preserved these conventions. This is not an official benchmark score or
independent confirmation of a candidate. PDEControlGym was separately audited
and not substituted.

Closest overlap: Kärcher–Grepl's certified state/adjoint reduced PDE control;
Rowley's balancing/POD distinction; Peherstorfer–Willcox operator inference;
task-aware identification; and recent control-specific balancing/neural
operator papers. Relevant methods and selected theorem assumptions were read;
some full proofs and further citation leads remain unaudited. No novelty claim
is warranted, and those open readings do not justify implementing a candidate
after the practical premise failed.

Mathematical/numerical evidence: 15 tests pass, including full raw-cost
reconstruction, true-plant performance identity, physical recovery, stable
balancing, alias and byte checks, isolation/continuation fixtures, and external
trace reconstruction. Finest independent MOL field errors are 2.02e-5 and
5.09e-5; M16-to-M64 expected-cost changes are <=.31974%. The declared
infinite-tail upper bound is <=.42999% of J16. No general stability, safety,
infinite-dimensional or statistical-population guarantee is claimed.

Resources: **151.550733 / 1,800 CPU seconds**, including all failed attempts
and 120 routine seconds. Peak recorded process RSS 350,404,608 B. The
300-second reserve was preserved. Resource inventory includes teachers,
training tapes, actual dense/basis/gain arrays, projection work and archives;
native Accelerate thread census and external allocator-only scratch were not
independently measured. One-worker serialization and one-thread settings were
used throughout. No GPU, paid service or budget increase.

Supported: the authorized small known-law, noiseless, full-observation problem
is cheaply solved by strong classical methods; reduction is optional here.
Not supported: new-method superiority, novelty, robustness to noise/partial
observations, broad PDE transfer, confirmatory benefit, or a universal claim
that control-sensitive representation never helps. Four fixed corners and
nested starts do not supply a population confidence interval.

**Next action: scientific review only.** Do not prepare/execute D3/D4, change
the cost, shrink rank, add noise, substitute another PDE or train an FNO to
manufacture a gap. No next single candidate hypothesis is justified by this
package. If a supervisor identifies an application-driven limitation, it
requires a new explicit problem, literature comparison, prospective gate and
authorization. Stopping is the current recommendation.

Reproduction/source paths: README.md, REPRODUCE.md, research/source_locks.json,
results/D2/manifest.json, configs/development.json, protocols/D2_development.md.
Protocol freeze: `28acc1f` before fitting. The final publication commit is
provided in the delivery message. Reporting runs executed: **0**.
