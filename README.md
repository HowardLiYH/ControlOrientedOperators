# Control-Relevant Operator Learning: D0–D2 feasibility

Status: **D0–D2 COMPLETE; STOP recommended for this formulation.** Development
only, 1 December 2026. Published in the public repository
[HowardLiYH/ControlOrientedOperators](https://github.com/HowardLiYH/ControlOrientedOperators).
Scientific review is required before any subsequent
stage. No candidate algorithm, D3/D4 run, neural training or reserved reporting
draw was executed.

Question: does a justified representation/data/compute restriction survive a
two-parameter physical estimator, full identified model, spectral/POD reduction,
and classical balanced truncation on periodic controlled advection–diffusion?

The two-parameter physical estimator and full fitted model matched the exact
finite-reference controller to numerical precision across four plants and two
costs. Worst excess cost: low-frequency **0.05093%**, POD **0.12244%**, balanced
**0.04441%**. Full 32-state planning took **0.679–0.834 ms** on this machine.
No application-specific resource restriction was supplied that would make
these full models infeasible. The independent ControlGym development check
also found full identification sufficient; rank-8 POD incurred about 1.7%
excess. No broad PDE-learning or population claim follows.

The useful finding is a no-go: energy and control objectives can differ, yet
strong classical methods leave too little practical headroom here to justify
the proposed new criterion. The remaining PDE/operator research direction
requires a separately reviewed problem with a real limitation.

| Review artifact | Contents |
|---|---|
| [decision.md](decision.md), [decision.json](decision.json) | Critical recommendation, supported/unsupported claims, next-stage stop |
| [Baseline feasibility](research/baseline_feasibility.md) | All absolute costs, differences, physical fits, compute and bytes |
| [Mathematics](research/mathematics.md) | Fourier/ZOH, Riccati, lifted control, Gramians, time coupling and tail derivations |
| [Prior art](research/prior_art.md) | Primary-source matrix, reading limits, current overlap and search log |
| [External benchmark](research/external_benchmark.md) | Two distinct pinned packages, native ControlGym check and setup failures |
| [Resource report](research/resources.md) | Charged CPU, memory, teacher/model/data accounting and limitations |
| [Reproduction](REPRODUCE.md) | Exact commands, environment pins and artifact verification |
| [Claim matrix](research/claim_matrix.md) | Evidence scope and claims that are not established |

Verification: **15 tests passed**, including independent MOL convergence,
stacked LQR, exact cost identity, saved-matrix/byte checks, all **4,096** internal
raw rollout costs, and external native traces. All failed setup/import attempts
are retained. Total charged CPU: **151.550733 s / 1,800 s**, including a
120-second routine allowance; no GPU or paid services used.

![Development control-cost comparison](results/D2/figures/03_true_cost_and_dimension.png)

Full evidence is in [results/D2](results/D2): 64 internal expected-cost rows,
common training tapes, 40 fitted model/cost artifacts, complete trajectories,
16 external reset/method rows, six figure pairs, and source/environment manifests.
These are fixed development cases, not confirmatory observations. The field
law has a nonzero spatial tail, quantified explicitly; numerical solver
verification is distinguished from external development validation.

Authoritative contracts remain unchanged in [contracts](contracts). The
[development freeze](protocols/D2_development.md) precedes fitting at commit
`28acc1f`. Coordination records: [progress](PROGRESS.md),
[decisions](research/decisions.md), and the append-only
[resource ledger](results/D2/resource_ledger.jsonl). No other project or GAUSE
workspace was changed; no other project's scientific outcomes were reused.

Only D0–D2 are authorized. Reserved reporting conditions remain unopened.

Publication receipt: the complete scientific package was verified on the public
default branch `codex/d0-d2-feasibility` at
[`81a71c669901796b061a04816fa44a36b62e282f`](https://github.com/HowardLiYH/ControlOrientedOperators/commit/81a71c669901796b061a04816fa44a36b62e282f).
The subsequent documentation commit records this receipt; its exact hash is
provided in the delivery message. The numerical artifacts are unchanged.
