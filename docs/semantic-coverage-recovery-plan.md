# Semantic Coverage Recovery Plan

Status: R1a plan, corrective plan, code and second frozen results independently
approved for the scoped stage. The bounded R1b.1 immutable-definition subgate is
approved for implementation; R1b.2 and later stages retain separate design gates.

## 1. Objective and baseline

Recover supported catalog cases through faithful semantic interpretation and
conversion to the official TileSight Program API. A new diagnostic, a more
specific refusal, or an accepted but semantically incomplete Program is not a
coverage improvement.

The preceding structured-semantics acceptance remains frozen. Its catalog has
273 cases: 127 complete, 140 refused and six construction failures. The initial
comparison had 148 complete, 119 refused and six failures. The 21 additional
refusals expose access/state conversion gaps; they do not prove that every
previous prediction was wrong or that these kernels are invalid.

The baseline source archive has SHA-256
`b91f5095a0b20b359c99998607eac6be901224b5ba9ad9d9385685b0b734af3d`.
Its independent acceptance and evidence are retained separately. Development
must use new run directories and must not modify that frozen source or evidence.
The working tree includes accepted uncommitted changes; HEAD alone is not a
sufficient source identity.

## 2. Architectural constraints

- Keep one semantic interpretation path: planned middle TIR, supplemented by
  device launch facts, to normalized contracts and official Program/analyze.
- Preserve the structure tree and definition-time expression contexts. Do not
  reintroduce a second parser in emission or use the old implementation as an
  alternative source of semantics.
- Keep physical storage identity, logical value versions, executed element
  counts, unique accessed elements, valid domains and allocated capacity distinct.
- A transformation must preserve computation, memory traffic and dependency
  meaning. Metadata accepted by Builder is not proof that the backend consumes
  it for these purposes.
- Do not classify kernels by name, remove safety checks merely to obtain latency,
  change catalog inputs, or add replacement cases to improve the denominator.
- Do not change upstream TileSight, introduce a private scheduler, weaken runtime
  identity checks, or collect new GPU measurements in this workstream.
- Unknown data-dependent work still requires explicit inputs. Unsupported target
  representations remain explicit refusals, not invented costs or dependencies.

## 3. Starting first-blocker inventory

Counts describe the first reported blocker, not all problems in each case.
Resolving one blocker can expose another; it is not a recovered case until the
whole model/report path succeeds with verified semantics.

| First-blocker family | Cases | Planned treatment |
| --- | ---: | --- |
| Access predicates and bounds | 25 | Active access domains and conditional values |
| On-chip partial regions | 24 | Selected reads, initialized regions and partial updates |
| Index mapping | 21 | Address-set and traversal contracts |
| Branch interpretation | 18 | Context-resolved control and target representability |
| Parallel/private state | 14 | Thread-private identity and update semantics |
| State versions and recurrence | 6 | Mutable destinations and iteration state |
| Operation/call semantics | 10 | Separate effect, counting and target contracts |
| Layout and conversion | 4 | Explicit representation transformations |
| Symbol/context workload | 3 | Separate context-resolution investigation |
| Device-function ownership | 14 | Separate launch-ownership investigation |
| Construction/lowering | 7 | Six failures and one lowering refusal; separate investigation |

The last three families must remain visible but are not silently folded into
the access-domain implementation. Multi-launch support, arbitrary data gathers,
new operation families and compiler/environment fixes need their own reviewed
plans after diagnosis.

## 4. Stage order and review gates

Every implementation stage requires a concrete design specifying input facts,
proof rules, target representation, rejection boundaries, affected files and
acceptance cases. The roadmap below does not authorize implementing all stages
under one approval.

| Stage | Scope | Required exit |
| --- | --- | --- |
| R0 | Target feasibility and recovery specifications | Independently reviewed consumption matrix and detailed R1 design; no product code changes |
| R1 | Guarded global reads and fully initialized selected on-chip reads | Verified end-to-end recovery in the admitted subfamilies |
| R2 | Partial writes and mutable state | Correct preservation of untouched values, update identity and dependencies |
| R3 | Context-dependent control and index transformations | Structurally proven domains and target mappings without data-value guessing |
| R4 | Remaining families | Separate plans based on remaining first and subsequent blockers |
| R5 | Frozen final acceptance | Read-only full-suite, catalog and report reconciliation |

R1 may require more than one implementation gate. For example, guarded loads
and selected reads may use different target contracts. Sharing access facts does
not justify merging unrelated lowering rules. R2 must not begin until R1 passes
code/result review or its remaining target limitation is explicitly reported and
the next stage is approved. Any expansion discovered during implementation
returns to design review before coding it.

## 5. R0 detailed execution plan

### 5.1 Questions and source checks

Inspect the pinned upstream TileSight implementation
`75428c41b7a1127497151a3db4316a1223d342cf` from Builder through analysis, not only
its public signatures:

1. What does a tensor-to-buffer copy with a padded destination preserve about
   valid bytes, output range and downstream arithmetic/reduction work?
2. What does a mapped input actually change: operand shape validation, reader
   attribution, dependency inference, storage traffic, or only metadata?
3. Can a selected read from a fully initialized shared/fragment buffer retain
   its producer dependency and executed-read count without implying a full read?
4. Can an accumulate operation read the preceding logical value while writing
   the same physical destination, without reading an uninitialized SSA output?
5. Which mechanisms can express preserved values after a partial update? If none
   is demonstrated, record that limit rather than promising a conversion.

### 5.2 Executable target probes

Use a new isolated evidence directory, a recorded environment and source hashes.
Probes may construct tiny official Programs but must not modify upstream or the
product implementation. Run with no GPU visibility and no NCU collection.

For each candidate, inspect the constructed Program and the analysis products
actually exposed by the pinned version: access ranges/bytes, compute work,
reader/writer attribution, emitted dependencies and final latency. A positive
probe must have numerical or structural assertions for the claimed behavior.
Absence of a field must be reported, not replaced by a fabricated observation.

Include controls that would expose an over-broad rule:

- A lazy guarded read whose inactive addresses are out of bounds, versus an
  eager expression where both operands must be validated.
- A fully initialized buffer with one selected element broadcast to many
  consumers, versus a selection that reaches uninitialized storage.
- Two different selected maps from the same buffer, versus a single merged
  operand with the maps lost.
- A first write followed by accumulation, versus an accumulation with no
  initialized incoming value.

Source-level checks supplement target probes: the official Builder has no TIR
expression evaluator. A successful target probe does not itself prove that the
adapter can recognize the corresponding source pattern.

### 5.3 Initial recovery candidates

Use the unchanged catalog definitions and record exact IDs in the R1 design:

- Guarded reduction inputs: `all-edge-f16-2x8192x64`,
  `any-edge-f16-2x8192x64`, `count_nonzero-edge-f16-2x8192x64`.
  Their valid source width is 64 while the expression/reduction lane extent is
  256. Identity-filled inactive lanes must not disappear from the modeled
  computation solely because their global reads are masked.
- Selected-read candidates: `batchnorm-infer-f16-c256-s8192` and
  `mamba-state-passing`. Establish initialized coverage, selected coordinates,
  physical participation and target consumption before admitting either.
- Other selected-read, padding, diagonal-write and recurrence cases are tracked
  as related but are not implicitly admitted by these examples.

A selected candidate that exposes an unrelated later blocker remains unresolved;
record both blockers and reassess the stage scope rather than changing the case.

### 5.4 R0 deliverables and stop boundary

- A consumption matrix: source fact, normalized fact, target field, actual
  consumer, checked result and unsupported boundary.
- Reproducible probes and their results, including negative controls.
- A detailed R1 plan with central contract changes and end-to-end case criteria.
- Independent review of the evidence and R1 plan before product changes.

If official Program cannot faithfully represent a candidate, stop that candidate
at this gate and identify the missing capability. Do not equate a stored index
map or a fractionally scaled operation count with preserved access semantics.

## 6. Implementation-stage verification

Each implementation stage must include:

1. Positive and negative semantic tests for the generic rule, including nested
   contexts and address/value/workload distinctions where relevant.
2. End-to-end target cases with checked workload, access and dependency facts.
   Report recovered IDs separately from cases that only changed refusal reason.
3. Full product tests and the five existing example bundles: GEMM, pipelined
   GEMM, GQA, GELU and Sum. Verify JSON, CSV, HTML and Perfetto where applicable.
4. A full unchanged 273-case catalog comparison, including all 127 baseline
   successes. Compare semantic/report fields and latency, not just counts.
   Any change to an existing success requires a reviewed correctness explanation;
   an unexplained status or numerical regression blocks stage acceptance.
5. Synthetic runtime-feedback regressions. Keep the two historical observation
   version mismatches explicit; no claim of new real-observation joint acceptance.
6. Independent code and result review. Review failures require corrections and
   re-review before advancing. Development-only guards use the established
   `dev_guard` marker; permanent behavior tests retain ordinary test names.

Record source hashes, upstream identity, catalog identity, commands, durations,
exact result counts and review outcome for each gate. Preserve generated-source
hash discrepancies without relaxing identity checks. At R5, freeze source first;
run final acceptance read-only and put findings into the next plan, not patches
inside the acceptance run.

## 7. Progress

- Plan drafted on 2026-10-15. The initial R0 phase made no product changes.
- R0 plan review: passed on 2026-10-15 by the independent
  `coverage_recovery_plan_review` session. Approval covers investigation, isolated
  probes and the R1 detailed design only, not product implementation.
- Review emphasizes separate source-side lazy/eager evidence; preservation of
  two maps from one buffer through name-based merging; and separate verification
  of valid bytes, identity-filled lanes and computation in the 64/256 case.
- Initial R0 execution started with R1 implementation gated on detailed review.
- Initial target probes cover ten small Programs. They confirm that Builder
  acceptance alone does not prove mapped bounds or initialization, and that
  direct mapped shared operands do not establish shared-read cost in these probes.
  Shape-derived tail ranges distinguish useful and executed work; their timing
  must not be described as necessarily shrinking with useful work. These are
  investigation findings, not new case admissions. R0 remains incomplete.
- Independent review accepts the initial ten-probe evidence only. Before adding
  more probes, strengthen the harness to assert every expected-success result
  explicitly; the reviewed output has no per-probe errors, but its current
  aggregate assertion does not enforce that for every future run. Remaining R0
  proof obligations and the R1 implementation gate remain unchanged.
- At the end of the initial R0 investigation, all 51 baseline source/test hashes
  matched the accepted snapshot.
- Follow-up source inspection corrected a probe-reporting error: compute's
  zero numeric backing fields are marked unknown by TileSight's traffic
  contract. Future consumption checks use `Traffic.value()`/knownness, not raw
  dataclass numbers. The original probe output is retained with this correction.
- R1a was proposed separately in `guarded-read-recovery-design.md`. A compact
  64-element fp16 load probe consumes 128 global bytes, 64 conversions and 256
  outer comparisons/selects, retaining a 256-wide reduction. The official
  serial operation order and read/write identities are checked. This proves
  target consumption, not source-guard inference or catalog recovery.
- R1a detailed plan and implementation passed independent review. The first
  frozen result review then found duplicated work for a guarded definition
  consumed by multiple stores. That run remains unaccepted. A separately
  approved corrective plan adds a bounded definition-consumer ownership gate;
  its code passed independent re-review before a second source freeze.
- The second frozen run on 2026-10-15 has 396 passing tests and two historical
  observation-version skips. All five examples complete. The unchanged catalog
  has 130 complete, 137 refused and six construction failures: three actual
  recoveries, with the original 127 successful latencies unchanged. Independent
  result review approved R1a and explained the exact generated-source digest
  pair in the one changed successful report. Byte-exact comparison still fails;
  runtime identity matching is unchanged. R1b remains a separate design gate.
- R1b investigation used actual planned captures for BatchNorm and Mamba, not
  the saved original PrimFuncs. A public-Program probe verifies explicit shared
  Store/Load consumption in serial regions. BatchNorm additionally requires
  one-time shared-definition evaluation and a proved full-CTA barrier. Mamba's
  physical replication and state carry remain outside this bounded recovery.
- [The selected-read design](selected-read-recovery-design.md) splits these
  prerequisites into two implementation gates. Independent amended-plan review
  approved R1b.1 only. R1b.2 requires separate approval; no additional catalog
  case has been admitted by these investigations.
- The first R1b.1 proof/value-projection slice passed independent code review
  after closing predicated-read, hidden-private-read and operand-identity gaps.
  Frozen regression has 438 passing tests and two historical observation skips;
  source/test hashes are unchanged. Actual BatchNorm records establish one
  definition owner, but formal materialization is not enabled. The next gate
  must prove logical value layout independently of physical execution lanes,
  including the `(tx,c)` versus `128*c+tx` distinction. Catalog totals remain
  those of accepted R1a, not a newly completed scan.
- The R1b.1 ordered materialization component passed independent plan and code
  review. Explicit test-only integration materializes the actual BatchNorm
  producer as four Loads, two Computes and two Stores, with 256 evaluations
  per producer operation. Its later selected-read refusal remains unchanged.
- Default activation was withdrawn after an impact audit identified nine
  newly refused historical successes. The default element route is unchanged;
  there is no user-facing switch or catch-and-fallback path for this component.
  An activation policy requires a separate design and review before R1b.2.
- Frozen component regression on 2026-10-15 has 465 passing tests and the two
  unchanged historical observation skips (134.045 seconds). All five examples
  complete. The fresh unchanged 273-case scan completes in 442.39 seconds with
  130 complete, 137 refused and six construction failures. Source/test hashes
  match before and after both tests and scan. These totals are not additional
  coverage; independent detailed result comparison is recorded separately.
- Investigation also found that TVM structural equality can equate expressions
  reading distinct same-shaped buffers. The component uses physical read
  identity before work counting, but the existing general counter is unchanged.
  Correcting that counter requires a separate reviewed scope and regression
  evidence; this component does not establish a global fix.
- Exact frozen result comparison also exposed an existing mixed-dtype tie:
  `_count_ops` selects the most frequent floating dtype from a set, making ties
  dependent on the Python hash seed. A CPU-only probe with seeds 0 and 1 and
  official public Builder replay exactly reproduces both observed `var_mean`
  phase timings. Its final kernel-body estimate is unchanged, but phase timing,
  single-CTA time, upper estimate and utilization differences remain recorded.
  The report's program projection also omits `compute_dtype`. Deterministic
  dtype selection and observability require a separate reviewed corrective
  plan; no fix is made inside frozen acceptance.
- Full-catalog byte-exact acceptance is not claimed: 127 of 130 successful
  reports are exactly equal; two differ in generated-source identity and one
  has the dtype-related timing differences above. Five example reports differ
  only in their frozen input file paths. Additional identity differences in
  refused cases remain in the external audit; unresolved pairs are not waived.
  Component approval does not replace the accepted R1a coverage baseline.
- Independent result review accepts only the inactive component. Exact CUDA
  pairs for AdaLayerNorm/log-softmax are explained by same-address scratch
  aliases; GroupConv2D differs by one proved redundant predicate. Four GDN
  identity pairs remain unexplained and retained without waiver. No GPU
  collection, catalog modification or acceptance-time code fix was performed.
