# Experiments And Evolution

## Reproducible workspace

Use one isolated workspace per model under the user-designated project/workspace. Reuse an existing project layout when present. Otherwise create a model-specific directory and keep generated outputs there, not in another model's directory or a shared NNBLAS generated-output tree.

Keep a compact `STATE.md` and append-only `optimization-results.txt`, plus `experiments.jsonl` when structured records are useful. Add `mapping.json`, `memory_plan.json`, and `capabilities.json` when those artifacts help reproduce the result. Keep each candidate and checkpoint in a unique directory. Record:

- Model, inputs, reference data, toolchain revisions, target library hash, board/product identity, and build flags.
- Parent checkpoint and the candidate's exact hypothesis, changed source/call, expected reduction in calls/bytes/cycles, extra launches, resource cost, risks, and fallback.
- Full-output correctness scope and result, per-operator tests, raw measurement samples, summary statistics, and comparison with the same-series baseline.
- Whether the result is measured speedup, memory-only reduction, correct but slower, failed, pending retest, or unresolved, with evidence paths.

Never overwrite the last known-good checkpoint. A candidate becomes current best only after full correctness, resource safety, same-condition measurement, and reproducible benefit. A failed or slower candidate records its failure evidence and returns to the prior best.

## Candidate search

Use profile and graph/dataflow evidence to rank candidates. Consider transfer removal, producer-direct output, fusion, splitting, branch scheduling, shorter tensor lifetime, weight layout/residency, DMA overlap, dispatch/synchronization cost, NNBLAS primitive changes, and alternative kernel organization. For every candidate state numerical-equivalence conditions, expected benefit range, extra launch and transfer costs, resource impact, implementation cost, and fallback.

When a candidate fails or shows no benefit:

1. Stop promotion of that candidate and preserve its evidence.
2. Verify profile coverage, actual call-site hit, source/binary identity, baseline identity, and timing boundary.
3. Re-diagnose other plausible mapping, scheduling, memory, or kernel-boundary options. A local failure only rejects the conditions actually tested.
4. Count the work against the task's iteration budget. A repair to a bound tool or interface also consumes iteration budget.

## Improvement and stopping rules

At task start, record the user maximum iteration count. Use 10 as the default when none is supplied. One iteration is one complete candidate cycle covering relevant quantization/graph or toolchain change, generation/build, correctness validation, and performance measurement. Do not reset, split, or rename iterations to evade the limit.

Stop the current model search when any condition applies:

1. The model structure is outside the underlying hardware support range and no validated legal mapping or decomposition exists.
2. Two consecutive iterations produce no verifiable quality improvement.
3. The completed iteration count reaches the user maximum or the default of 10.

A verifiable improvement requires correctness to pass and a predeclared quality metric to improve beyond measurement noise without violating another hard acceptance limit. A failed or inconclusive measurement is not an improvement. A new improving iteration resets the consecutive-no-improvement count. One failed candidate is not by itself evidence that the entire model reached a hardware limit, but alternative reasonable candidates still count toward the two-iteration and total-budget rules.

Record genuine capability ceilings with evidence, such as unsupported operations/types/shapes, compiler limits, unavailable compiler features, fixed memory/bank limits, or target intrinsic constraints. Do not keep burning board time once all remaining feasible paths are blocked. Do not claim global optimality; report the best tested candidate.

## Evidence-backed skill evolution

Separate model-specific case facts, platform/version constraints, and cross-model methods. A single-model result enters a case or pending candidate and does not automatically become a general rule. No board evidence means hardware guidance remains explicitly unverified.

Track a proposed method change through observation, candidate, validation, promotion, or rejection. Record an improvement ID, parent method version, triggering case, old-method defect, proposed rule, applicability, evidence, affected regressions, result, and rollback. Before promotion, add counterexample/boundary tests and run affected host regressions. Changes to target execution, NNBLAS behavior, ABI, or scheduling need the relevant operator tests and whole-model board evidence. State all unrun validation.

Update case evidence first, then the relevant skill/reference/platform guidance, then the orchestration prompt if still necessary. Version the shared skill methods and keep prior evidence recoverable. Do not modify methods without new evidence. Method promotion is independent of promoting a model checkpoint. Revert a method that causes missed checks, incorrect generalization, unrepeatable performance, or resource misclassification while preserving the failed evidence.

Across sessions or base models, resume from the model's state and verified checkpoint, not conversational memory. Recheck hashes, method version, and measurement conditions before continuing.
