# Start Here — Parallel Research Feasibility Portfolio

**Four separate proposed research projects, one shared rigorous lifecycle.**  
Version 1.0 · 1 December 2026

This package expands the previous research-lifecycle discussion and the supplied 31-page *Control-Relevant Memory and Control-Oriented World Models* roadmap into executable research-planning documents and copy-ready Codex directives. No new project has been trained, tested, or proved novel in preparing these files. Their constants, candidate mechanisms and future experimental margins are prospective recommendations.

## Files and launch procedure

| File | Use |
|---|---|
| [00_RESEARCH_LIFECYCLE.md](00_RESEARCH_LIFECYCLE.md) | Permanent, detailed research operating manual; lifecycle, statistical and verification standards, decision templates. |
| [01_OPTION_A_IMPLEMENTATION.md](01_OPTION_A_IMPLEMENTATION.md) + [PROMPT_A.md](PROMPT_A.md) | Control-relevant memory for continual system identification. |
| [02_OPTION_B_IMPLEMENTATION.md](02_OPTION_B_IMPLEMENTATION.md) + [PROMPT_B.md](PROMPT_B.md) | Control-relevant model error under misspecification. |
| [03_OPTION_C_IMPLEMENTATION.md](03_OPTION_C_IMPLEMENTATION.md) + [PROMPT_C.md](PROMPT_C.md) | Structured shared-basis adaptation and recurrence. |
| [04_OPTION_D_IMPLEMENTATION.md](04_OPTION_D_IMPLEMENTATION.md) + [PROMPT_D.md](PROMPT_D.md) | Control-relevant operator learning and PDE reduction. |

For each new project/workspace, attach the lifecycle manual, its corresponding implementation file and this guide. Optionally attach the original research roadmap PDF as supporting context. Paste the matching `PROMPT_*.md` into that project's Codex session. Specify the intended local repository/worktree and whether remote publication is authorized. The prompts are ready to copy; no extra long preparatory design request is needed. They authorize **actual bounded classical feasibility implementations and development experiments**, not four full novel-method training programs or publication. Review candidate methods and reporting protocols separately.

```mermaid
flowchart LR
    L[Shared lifecycle and numerical standards] --> A[A0–A2: Memory]
    L --> B[B0–B2: Misspecification]
    L --> C[C0–C2: Shared basis]
    L --> D[D0–D2: PDE]
    A --> R[Comparative scientific review]
    B --> R
    C --> R
    D --> R
    R --> G[Select one main project, defer or stop others]
    G --> F[One justified candidate and frozen reporting protocol]
```

## Recommended priorities and boundaries

| Option | First milestone | Why it might stop | Priority after initial review |
|---|---|---|---|
| A | Exact stats, model/controller banks, return-time control and geometry diagnostics | Dense sketches may cost more than old models; classical banks may already solve recurrence | First if real memory bottleneck exists |
| B | Weight-invariance and constrained counterexample; strong direct task-aware reference | Existing control-aware approximation already solves it, or reduced model not needed | Co-primary feasibility; fallback if A redundant; may be scientifically cleaner |
| C | Source-trained fixed basis, coefficient estimation and recurrence; mismatch test | Frozen basis or simple physical estimator already sufficient | Conditional on genuine basis-change problem |
| D | Verified Fourier solver, physical coefficient fit, classical reduced models | Exact/modal identification or classical goal-oriented reduction already adequate | Later if physical/operator gap survives |

All four can progress in parallel during **literature, derivations, small verified baseline work**. Do not combine all four mechanisms, and do not presume all four become papers. On a single CPU-based machine, scientific computation should be scheduled conservatively. The startup cap is proposed at 1,800 CPU-seconds per project, aggregate 7,200, with 300 seconds reserved inside each cap for verification/report, one numerical thread per process and no more than two scientific processes concurrently across all projects. If shared aggregate monitoring is unavailable, serialize scientific jobs. Never infer actual runtime from the old GAUSE studies; measure the new workload. No GPU/cloud purchase is authorized.

## Before executing development (all projects)

Create a concise signed-off development config: exact generator or simulator version, dimensions/units, seeds, common data/goal/behavior contract, baseline list, observation and resource accounting, fixture tolerances, pilot decision preferences and failure handling. The defaults in the implementation files may be adjusted **before** performance inspection with a documented scientific reason; they are not locked reporting protocols. Profile a representative development fixture first. Require a conservative bound of charged CPU + twice the projected remaining scientific work + 300-second reserve <= 1,800 for that project. Use measurements, not optimistic assumptions. Stop when impossible to meet cap; preserve incomplete evidence. Do not silently remove strongest reference or external validation to call the gate passed.

## Cross-project learning without leakage

- Keep four separate repositories or isolated worktrees, logs and seed namespaces. Keep all previous GAUSE evidence intact. Do not overwrite another agent's changes.
- Share only immutable, verified common numerical utilities: ridge/RLS, finite-horizon signed-gain LQR, covariance/cost evaluator, Riccati sensitivity, seed generation, paired statistics, resource monitor. Copy exact versions/hashes and tests; never silently change behavior across projects. Record source and license.
- Share *development* findings as dated research memos. If B establishes a useful control-metric limitation, A or D may adopt it before their own protocol freeze with a recorded rationale. A finding from an already opened reporting set cannot become independent confirmation in another project using the same evidence.
- Do not share hidden truth, future schedules, oracle solutions, held-out parameter lists or reporting outcomes with learners. Evaluation access and learned state must remain separate. A/B/C may reuse general mathematics but have different questions; D's discretized PDE reference is not an additional independent replication of B simply because it uses the same task metric.
- Never reuse a prior result as a fresh seed. Never reinterpret a failed criterion after the fact. A project that stops because classical methods suffice has produced useful information.

## Common result and gate memo (send this back for joint review)

Each Codex session should return a short summary and exact artifact paths, not only “completed.” Use this schema in a Markdown decision memo and optional machine-readable `decision.json`:

```yaml
project: A|B|C|D
stage: A0-A2|B0-B2|C0-C2|D0-D2
status: COMPLETE|BLOCKED|INCOMPLETE
hypothesis_status: SUPPORTED_IN_DEVELOPMENT|MIXED|NOT_SUPPORTED|NOT_TESTED
current_question: ...
closest_prior_art: [{source: ..., exact_overlap: ..., remaining_gap: ...}]
mathematics: {established: ..., verified_derivations: ..., open_proof_obligation: ...}
strongest_baseline: {method: ..., outcome: ..., resource_use: ..., limitations: ...}
nontrivial_problem_exists: YES|NO|UNCERTAIN
candidate_needed: YES|NO|UNCERTAIN
external_development_check: {status: ..., source_and_version: ..., finding_or_blocker: ...}
verification: {passed: ..., failures: ..., artifacts: ...}
resources: {cpu_charged: ..., cap: 1800, peak_rss: ..., memory_accounting: ...}
claims_supported: ...
claims_not_supported: ...
recommendation: CONTINUE|REFORMULATE|DEFER|STOP
next_single_hypothesis_and_gate: ...
source_and_reproduction_paths: ...
reporting_runs_executed: 0
```

Report exact baseline performance and units, not just percentages; raw per-unit outcomes, failure cases and all choices. A positive development result does not establish a confirmatory effect. When revising a hypothesis, document why, what changes, what remains fixed, and what fresh evidence will test it. No automatic additional candidate variant or larger budget.

## Joint review before committing to a paper

Compare the four memos using these questions (not a numerical score that rewards favorable pilot metrics):

1. Can we explain one narrow nontrivial scientific question to a supervisor, with an exact falsifier?
2. What is the closest prior work and precise unresolved distinction? Has it actually been read?
3. What mathematical result could be new and proved, rather than just a known identity or simulation?
4. Does the strongest simple/classical/published baseline leave a justified gap under a realistic resource contract?
5. Is there one identifiable intervention, with a fair matched control and no oracle advantage?
6. Can an independently maintained physical or PDE benchmark test the central question early?
7. Is the intended computation/data burden feasible on available resources?
8. Would a negative result still resolve a useful question, and is the stopping criterion clear?

Select one lead project if it passes. Preserve B as fallback if A's memory issue is trivial; defer C and D unless their distinct questions justify the effort. Any further candidate training, full confirmatory matrix, increased budget or external reporting requires a separate approved prospective protocol. Keep publication claims proportional to evidence.

The purpose of the parallel start is to **choose the right scientific problem sooner**, not to increase the number of mechanisms or trials. Finish GAUSE as its own honest empirical report rather than requiring these new papers to validate its old architecture.
