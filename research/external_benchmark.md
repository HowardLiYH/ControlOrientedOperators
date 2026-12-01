# Maintained benchmark audit and development check

Final status: **COMPLETE_DEVELOPMENT_INTERFACE_CHECK**. Failed setup/import
attempts remain under results/D2/logs/ and results/D2/external/attempt*.json.
The same pinned benchmark was used after dependency repair. No source changes,
warning suppression, replacement PDE or neural training were performed.

| Contract | Internal PDE | Pinned ControlGym CDR |
|---|---|---|
| Source | Project exact Fourier implementation | [86f4d02680c1c5f20e1f6b3a846b5ed57cbc3852](https://github.com/xiangyuan-zhang/controlgym/tree/86f4d02680c1c5f20e1f6b3a846b5ed57cbc3852), package metadata 1.0.0, MIT |
| Domain/state | [0,2pi], 16 mean-zero real pairs | [0,1), 32 real grid states, includes mean and real-projected Nyquist mode |
| Dynamics | c,nu unknown; no reaction | Native c=.1, nu=.002, reaction=.1 |
| Solver | Exact modal ZOH | DFT diagonal exponential for A, then real part; `integration_time=None` |
| Input | One smooth distributed actuator, exact time integral | Eight top-hat support columns; x+=A x+control_sup u. **Discrete kick**, not integrated continuous forcing |
| Step length | .05 | .1 |
| Observation | Full current modal state | n_observation=32 gives C=I. step returns C x_t before update; `info['state']` is x_(t+1) |
| Noise | None | Both process and sensor covariance set to zero, explicitly adapted from defaults |
| Initial condition | Gaussian modal reset law | Native random-amplitude/spread sech-shaped profile |
| Reward/cost | Stage .05xᵀQshape x+.005u², terminal Qshape | Native negative x_tᵀx_t+u_tᵀu_t, no dx/dt factor; Qf=0 |
| Bounds | Unconstrained | Default spaces unbounded; no clipping introduced |
| Termination | H=30 | Native n_steps=30; reward truncation remains native/unbounded |

The CDR source, parent PDE reset/reward/observation/action support, FFT utilities,
factory, package dependencies and license were inspected. Source hashes are in
source_locks.json. The mean grows with exp(.1*.1), giving spectral radius
1.010050167084169; infinite-horizon stable-plant balancing cannot be transferred
unchanged. Finite-horizon LQR remains well defined. The source's real Nyquist
projection is retained, not silently replaced with our Fourier convention.

Native transition, reward and observation-timing residuals were zero in the
fixture. Resolved-mode error was 1.2864e-14; reset determinism passed. All
controllers use the allowed full-state interface from info. Data: 200 native
transitions on common iid eight-input tapes, training seeds 410191–410210;
evaluation resets 410291–410294, all development-only. Full OLS design rank
40/40. Fitted A/B relative errors: 3.72e-14 and 2.08e-15.

FullID matched FullTrue costs (4.359–6.915 native units) on every reset. POD8
cost 4.431–7.032, excess 1.6625–1.6944%; zero control cost 68.135–116.578.
Full fit CPU .452 ms and full planning .777 ms on this machine. These timings
exclude package startup, which is charged separately. FullID model/gains use
71,680 numeric bytes; POD model/basis/gains use 18,432. The raw rows/traces,
exact transitions and fitted models are published, with no selected failures
removed. One external parameter setting and four nearby native resets do not
establish broad transfer, and no candidate was tested.

This is an independently maintained **development** implementation check using
a custom noise-free/full-state protocol. It is not an official benchmark score,
external confirmation, or validation of the ZOH continuous-actuator contract.

## Distinct PDEControlGym contract

[PDEControlGym 96e1661954a0781c27cf015cf38845a81044403e](https://github.com/lukebhan/PDEControlGym/tree/96e1661954a0781c27cf015cf38845a81044403e)
was pinned separately. The 1D parabolic implementation uses explicit finite
differences, a zero left boundary, right Dirichlet/Neumann control, normalization
of boundary input, configurable full/boundary sensing, and reward callbacks.
Reset functions are supplied by the caller. Its README declares CC BY-NC-SA
4.0; a root LICENSE file was absent in the inspected version. It was not run
or redistributed and was never substituted for ControlGym.

## Dependency history and limits

The initial shell-created Python 3.10 environment lacked SSL/NumPy. Corrected
explicitly to the verified Python 3.11 runtime. Standard ControlGym import then
failed under torch 2.2.2/NumPy 2.4 because the source globally promotes warnings
to errors. An isolated external environment was prepared; its first NumPy
wheel download was truncated and invalid. A single network retry succeeded.
An attempted import after that failed download also failed for missing Gymnasium;
it is retained, not hidden. Final execution used NumPy 1.26.4, SciPy 1.16.3,
Gymnasium .29.1 and torch 2.9.1, matching the relevant upstream dependency
ranges. Inherited unrelated CVXPY/llama-index dependency warnings are preserved;
neither package was imported or used. Reproduction uses a clean venv to avoid
those irrelevant host-package conflicts.
