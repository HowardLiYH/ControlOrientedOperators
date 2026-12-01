# Claims and limits

| Claim | Evidence | Scope / limitation |
|---|---|---|
| Exact spectral reference implements the stated periodic mean-zero ZOH PDE | Analytic fixtures, augmented exponential, independent MOL and refinement results | Numerical verification on declared fixtures; not general physical validation |
| Two physical coefficients suffice here | Four recovered parameter pairs, 21–24 residual calls, oracle-equivalent true cost | Noiseless full-state exact-law setting; not a sample-complexity theorem |
| Conventional full identified operator suffices | Rank-verified block OLS, true plant cost and fitted-matrix audit | Known modal-block structure; external dense OLS separately tested |
| Classical reduction is adequate at r=8 here | All eight fixed plant/cost cases, worst excess <=.001225 | Four corners, two costs, no population inference or rank frontier |
| Energy and control can rank representations differently | POD/low-frequency/balanced prediction and true-cost diagnostics | Descriptive, small effects; known conceptual distinction, not novelty |
| No demonstrated deployment bottleneck justifies a new method | Sub-ms full planning; exact storage and projection measurements | No application-specific ceiling supplied; machine-specific timings |
| Pinned ControlGym interface is usable | Native reset/timing/modal checks, 200 transitions, four resets, raw traces | Different discrete-kick plant; custom full-state/noise-free development check |
| Proposed D3 is superior | **NOT SUPPORTED / NOT TESTED** | No candidate fitted; no surviving practical prerequisite |
| Any theorem/algorithm is novel | **NOT ESTABLISHED** | Primary audit shows substantial old and current overlap; not exhaustive |
| Confirmatory or independent population benefit | **NOT TESTED** | Reporting draws untouched; reporting_runs_executed=0 |
| All PDE/operator learning is unnecessary | **NOT SUPPORTED** | Conclusion limited to this small, linear, known-law contract |

No p-values or population confidence intervals are reported. Held-out starts are
nested within four fixed development plants. Numerical equality is not a
statistical equivalence study. Failures are environment/access failures, not
algorithm failures; they remain in the resource ledger and logs.
