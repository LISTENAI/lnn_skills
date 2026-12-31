# Mapping And Kernel Strategy

## Evidence-first backend capability

Build an operator capability matrix from the actual target archive and simulator, headers, source, compiler output, and board probes. Keep evidence levels separate:

- Symbol present in an archive, including archive member and library hash.
- Header declaration and ABI checked.
- Implementation inspected or implementation unavailable.
- Host/simulator build and operator differential test passed.
- Target-board test passed for specified shapes, dtypes, layouts, and parameters.

A symbol alone does not prove semantics or supported shapes. Record input/output/weight/bias types, quantization, layout, alignment, limits, workspace, memory domain, activation behavior, DMA use, and validated shapes. Check implementation branches rather than inferring support from operator names.

For each ONNX node, preserve a stable source identity and record its shape rule, quantization semantics, weight/bias packing, rounding, saturation, layout, memory placement, workspace, and selected kernel/operator. Pay particular attention to ConvTranspose axis transforms and flips, depthwise padding, GEMM transpose and leading dimensions, and backend-specific activation encodings.

## Algorithm-engine-aware lowering

Discover the actual product topology. Confirm algorithm-engine kinds and counts, compiler/runtime support, shared or private memories, concurrent execution rules, synchronization, DMA ownership, and scheduling constraints. A chip family name or a library symbol is insufficient to infer the product configuration.

### One algorithm engine

Evaluate mapping the complete ONNX graph into one model-specific kernel. The goal is to reduce inter-kernel dispatch and intermediate tensor traffic. Before choosing this path, establish bounds for generated instruction/code size, compiler limits, register and on-chip memory use, workspace, DMA lifetime, and worst-case execution time. Build and validate the complete graph. If the toolchain or resource limits reject the fused graph, report the measured or compiler-reported boundary and use a justified segmented-kernel fallback only when the product contract allows it.

### Multiple algorithm engines

Prefer reusing validated NNBLAS operators and layouts, organized into kernels and schedules that fit the real engine topology. This controls per-kernel instruction growth and avoids duplicating existing implementations. Use profiling to justify custom fusion or a model-specific kernel. Any replacement must prove numerical equivalence, resource safety, correct cross-engine synchronization, and an end-to-end benefit. A subgraph confined to one engine may be fused independently when its code size and resources remain bounded.

For either topology, record the engine assignment per graph node, kernel boundaries, code/instruction sizes, peak resources, dispatch and transfer costs, synchronization, evidence, and fallback.

## tPacker as an assistant

tPacker can analyze, transform, pack, and generate a candidate. Inspect its current source and CLI before use. Its graph representation or supported rewrite set is not the definition of the solution space. Compare generated decisions with ONNX semantics, NNBLAS behavior, target intrinsic constraints, memory planning, and validation evidence. When it cannot represent a valid candidate, extend/fix it or implement an independent lowering path.

Distinguish these concepts in reports:

- Deployment subgraph boundaries that create separately scheduled resources.
- Streaming graph rewrites that add persistent history/state interfaces.
- Internal hardware-operator splitting used to meet kernel limits.
- Kernel fusion or whole-graph single-kernel lowering.

Do not use a deployment split to hide a single-operator kernel limitation. Generate a resource DAG for branched/split graphs and verify every original output and cross-resource tensor end to end.

## Memory, scheduling, and DMA proof

- Keep graph dependencies topological. Track each tensor through its real producer, last consumer, aliases, and final output lifetime.
- Treat distinct read/write storage as simultaneously live unless the implementation proves in-place support.
- Include alignment padding, kernel workspace, DMA slots, prefetch, resident weights, shared memory, and PSRAM in the resource plan.
- Prove every added weight, bias, staging, and workspace address is within the allocator's actual requested range. Initialize the source before copying.
- Record DMA producer, consumer, channel, start/wait, and overlap interval. Do not release or overwrite a slot before completion.
- For persistent state or streaming graphs, test multiple consecutive frames on target hardware. A host pass does not prove cross-frame board correctness.

## Correctness progression

Establish a conservative full-output-correct baseline before performance work. Test each changed operator against an independent reference using identical inputs and weights, then validate the whole model or resource DAG. Cover odd and non-aligned shapes, positive/negative boundaries, rounding boundaries, zero/nonzero bias, supported dynamic-shape extremes, and alias/capacity cases for APIs that expose pointers and sizes.

Default acceptance is byte-for-byte equality of all outputs. Existing input/golden pairs must be checked against an independent host reference before use as deployment evidence. Additional test outputs must come from an independent reference path, not the implementation under test. Do not relax comparison, precision, or golden data to pass a candidate unless the user explicitly specified that acceptance contract.

On mismatch, record the first differing intermediate tensor, source ONNX node, element, expected and actual values, shape/dtype/quantization, and dump paths. Fix semantics before performance work.

## Profiling and measurement

Use tProfile or an equivalent bound tool to cover real calls. Separate CPU, algorithm-engine, DMA, wait, and unattributed costs where the platform supports this. Confirm the modified path is actually called and that source, parameters, and firmware identity reflect the candidate.

Keep instrumented profiles separate from clean production timing. Freeze model, input, compiler flags, library, clock, cache, input/output protocol, and per-inference timing boundary. Report one-time initialization separately, and do not move work that belongs to each inference outside the measured interval. Save raw repetitions and robust statistics. If measurement noise covers the apparent gain, alternate baseline and candidate under the same session and mark the result pending until evidence resolves it.
