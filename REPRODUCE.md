# Reproduce the D0–D2 package

Do not run D3/D4 or generate reserved reporting conditions. Existing results are
immutable evidence: scripts refuse to overwrite training/fitting/evaluation.
Work in a fresh checkout/copy to regenerate, and archive the delivered results
under `results/published` before running. Never reset an active project's CPU
ledger; a separate reproduction has a separate, explicitly labeled ledger.

## Inspect and verify the published results

From the repository root, use an explicitly selected Python 3.11 executable.
The original run used `/usr/local/bin/python3` (3.11.1 on macOS arm64). Do not
let a login-shell pyenv selection silently change the runtime.

```sh
/usr/local/bin/python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python scripts/charged.py --label reproduction-audit --projected 30 -- .venv/bin/python -m unittest discover -s tests -v
```

This reconstructs the saved full-order rollout costs, verifies model/tape
hashes and byte counts, validates the external saved costs, and checks the
mathematical fixtures. The same ledger grows; it is not cleared. Runtime/BLAS
differences may alter last-bit values and timings; scientific tolerances are
in configs/development.json. Original numerical results are float64.

## Fresh regeneration (separate research copy only)

The following archival step preserves every published outcome. Do not execute
it in an active shared project. A clone of this completed repository is the
recommended isolated location.

```sh
mv results/D2 results/published
mkdir -p results/D2/logs results/D2/figures
head -n 1 results/published/resource_ledger.jsonl > results/D2/resource_ledger.jsonl
.venv/bin/python scripts/charged.py --label fixtures --projected 20 -- .venv/bin/python -m unittest discover -s tests -p test_numerics.py -v
.venv/bin/python scripts/charged.py --label profile --projected 20 -- .venv/bin/python scripts/profile.py
.venv/bin/python scripts/charged.py --label convergence --projected 60 -- .venv/bin/python scripts/verify_reference.py
.venv/bin/python scripts/charged.py --label training --projected 5 -- .venv/bin/python scripts/generate_training.py
.venv/bin/python scripts/charged.py --label fits --projected 20 -- .venv/bin/python scripts/fit_baselines.py
.venv/bin/python scripts/charged.py --label evaluate --projected 30 -- .venv/bin/python scripts/evaluate.py
```

The inherited 120-second allowance is charged to this **new reproduction**;
the original ledger is preserved in results/published. A study failure exits
nonzero; stop and inspect it before the next dependent command. Every numerical
command uses one thread and `/private/tmp/control-research-scientific.lock`.
On another OS, use an equivalent shared `/tmp` lock prospectively and document
the portability change. A lock coordinates only processes honoring it; it is
not control over arbitrary unrelated applications.

## Native external benchmark

Use a second clean venv for its dependency contract. Torch is imported by the
upstream package but **no tensor model, GPU computation, or RL training is run**.

```sh
/usr/local/bin/python3 -m venv .venv-external
.venv-external/bin/python -m pip install -r requirements-external.lock
mkdir -p .cache
git clone https://github.com/xiangyuan-zhang/controlgym.git .cache/controlgym
git -C .cache/controlgym checkout 86f4d02680c1c5f20e1f6b3a846b5ed57cbc3852
.venv/bin/python scripts/charged.py --label external --projected 60 -- .venv-external/bin/python scripts/external_controlgym.py
.venv/bin/python scripts/charged.py --label analysis --projected 30 -- .venv/bin/python scripts/analyze.py
.venv/bin/python scripts/charged.py --label inventory --projected 20 -- .venv/bin/python scripts/resource_inventory.py
.venv/bin/python scripts/charged.py --label final-audit --projected 30 -- .venv/bin/python -m unittest discover -s tests -v
```

For source inspection only, PDEControlGym is pinned to
96e1661954a0781c27cf015cf38845a81044403e. It is not a dependency or replacement
experiment. Source URLs/hashes and paper reading status are in research/.

Generated files: full training tapes, learner-only config, 40 fitted model/cost
artifacts, 64 summary rows, 4096 paired rollout rows and complete trajectories,
reference/refinement results, external native traces, six figure pairs and an
append-only resource ledger. No stochastic reporting population is generated.

The raw `.npz` archives include all trajectories and can be larger than the
deployed models. The resource report distinguishes research evidence on disk,
training/teacher arrays, numerical model state, Python process RSS and common
cost/actuator data. Package versions and local file hashes are in the manifest.
