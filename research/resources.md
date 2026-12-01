# Resource ledger and capacity accounting

Final numerical work is complete. **151.550733 CPU-seconds charged** against
1,800: 31.550733 measured user+system CPU in scientific/dependency subprocesses,
plus 120 declared routine seconds for shell, source acquisition/reading, editing,
metadata/hash work and publication. Failed attempts are included. The 300-second
verification/report reserve remained available. No GPU/cloud spend.

scripts/charged.py sums child user+system CPU and appends one event per attempt
under the existing portfolio serialization lock. Each event includes wall time,
exit status, maximum process RSS and log hash. The first measured preflight
was .034684 CPU seconds for 20 representative units. Its deliberately inflated
remaining-work estimate was 120 seconds; the gate lhs was 660.755597<1800.
The external fixture was separately profiled before its fits. Budgets were not
reset during runtime repairs. This ledger is local compute accounting; remote
search/model service CPU is unavailable and is not invented.

Maximum recorded process RSS, including installation: **350,404,608 bytes**
(334.172 MiB), below 2 GiB. Final native external process: 288,620,544 bytes.
Internal science/analysis peak: 118,685,696 bytes (113.188 MiB), below the
128 MiB numerical scratch cap even including the interpreter. External array
scratch is structurally estimated below 16 MiB; external allocator-only peak
was not separately instrumented. Do not confuse this estimate with measured RSS.

All numerical subprocesses requested one thread via OPENBLAS/OMP/MKL/VECLIB/
NUMEXPR settings, and D ran one scientific worker under a shared file lock.
Apple Accelerate was identified by NumPy, but threadpoolctl returned no pool
inventory for it. Therefore a native per-thread census was not independently
verified. The lock serializes cooperating portfolio jobs, not arbitrary apps.

## Models and teachers

| Method | Estimated scalar dynamics parameters | Actual dynamics arrays | Basis | H=30 gain sequence | Total numeric deployment state |
|---|---:|---:|---:|---:|---:|
| PhysicsID | 2 | 8,464 B (expanded A,B plus 16 B coefficients) | 0 | 7,680 B | 16,144 B |
| FullID | 96 (16 independent 2x2 A and 2x1 B blocks) | 8,448 B (dense allocated form) | 0 | 7,680 B | 16,128 B |
| LowFreq / ReducedPrediction alias | 72 | 576 B | 2,048 B | 1,920 B | 4,544 B |
| POD | 72, plus learned basis | 576 B | 2,048 B | 1,920 B | 4,544 B |
| Balanced | Reduced arrays derived, not separately fit | 576 B | 4,096 B (trial and test) | 1,920 B | 6,592 B |

Balanced additionally needs the full fitted teacher: 96 free parameters,
8,448 B dense arrays, common training data, Gramian computation and its fit CPU.
Full model finite Gramians saved for diagnostics add 16,384 B per model/cost
artifact; they are research/training diagnostics, not part of feedback state.
The teacher's actual fit took .360–.453 ms per plant; reduction .606–.905 ms
per cost. Synthesis is separately counted. No teacher is free.

Known shared synthesis inputs add 16,648 B for b,Q,Qf,R. Scalar configuration,
JSON metadata, code/runtime and array-object overhead are not mislabeled as
learned numeric parameters: manifests record metadata/archive sizes and RSS
includes live overhead. A compact implementation could store PhysicsID's two
coefficients in 16 B or FullID's blocks in 768 B, but this report uses actual
expanded arrays and does not claim those hypothetical savings were deployed.

The implementation stores full-state gains for full models and explicitly
projects the full field for reduced feedback. Full action CPU was .555–.627
microseconds; reduced action CPU about 1.080–1.190 microseconds, including
projection. Reduced dimension did not improve this tiny implementation's
action latency. This is descriptive local timing, not a portable performance
claim. A low-frequency slice or precomposed gain could change the trade-off;
neither optimization is needed or undertaken to rescue a research claim.

## Data, training state and evidence on disk

Each plant supplies 200 transitions, with X(200x32), U(200x1), Y(200x32):
104,000 numeric bytes, plus 1,600 segment-index bytes. Offline fitting loads
the complete tape, not a free history cache. Physics fits use 21–24 actual
residual evaluations, each reading the same 200 tuples; there are no extra
simulator queries. POD uses all 200 current snapshots. All reference-fitting,
projection, SVD and LQR work is within the measured process charge.

800 internal training transitions, 122,880 internal evaluation transitions,
35,840 zero-action prediction-rollout transitions, 200 external training
transitions and 480 external evaluation transitions were used, plus declared
fixtures/reference calculations. Common second moments allow exact expected
costs without new learner observations. The primary raw rollout table has
4,096 rows; the external table has 16 rows. D-ReducedPrediction duplicates the
fixed-space baseline by definition and is not an independent fit or replicate.

There are 50 numeric `.npz` artifacts, totaling 33,286,179 compressed bytes and
34,821,760 uncompressed numeric bytes. Full per-key shapes/dtypes/bytes are in
resource_inventory.json; separate `.npy` starts, CSV/JSON/text and figure files
are included in the file manifest. Evidence archives are not learner memory
or a deployment storage claim. No online adaptation/checkpoint-reload learner
exists in this project. Saved arrays and RNG/plant continuation are verified.
