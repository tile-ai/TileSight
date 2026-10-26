# Dependency conditions and local effects

Updated: 2026-10-25. Status: clear-effect and pure expression may-read slices
implemented, reviewed and catalog-validated; ordinary CTA synchronization first
slice implemented and code-reviewed, regression/examples verified and catalog
scan in progress.

## Review boundary

Independent review approved the direction and the first slice: a shared operand
effect contract, constant clear selectors for verified GEMM/reduction schemas,
and their data start/completion events. Geometry remains unique per operand.
Workload and dependency independently query the same selector source location.
Unknown or symbolic selectors retain their possible read and local diagnostic;
this slice does not remove their existing opaque treatment.

Lazy conditions, synchronization separation, invocation-aware cross-loop
conditions, unknown-effect propagation and loop-break semantics require separate
implementation reviews. The supported pure lazy-expression subset has now
completed its separate review and validation, recorded below. In particular,
condition identifiers must distinguish
P(i) from P(i+d), and unknown external writes must not yield a false unique writer.
The reviewer ran the existing regional/loop-closure tests: 22 passed.

### First-slice implementation and verification

`access_effects.py` owns the verified clear operand schemas. Structure inventory
attaches `AccessEffect` records to the existing output access, without duplicating
its geometry. Each consumer independently resolves the original selector location.
Dependency interprets constant 0/1 selectors; symbolic or unavailable selectors
retain the possible read and the existing conditional-effect diagnostic. Only
verified GEMM/wgmma GEMM (19 operands) and reduction (5 operands) signatures gain
the corresponding data completion/start interpretation. This represents required
data order, not proof of an inserted device synchronization instruction.

Independent code review passed, including the added assertions for destination
read bytes and a retained RAW candidate under unknown clear. Validation on the
frozen remote snapshot completed as follows:

- Dependency and local workload regression: 239 passed in 200.08 seconds.
- Strengthened effect tests rerun: 12 passed in 0.69 seconds.
- Four primary examples plus `gemm_pipelined`: workload operation facts unchanged.
  Full workload records match after sorting the pre-existing unordered definition
  and protected-variable lists; no numerical fields were excluded from comparison.
- Full default model estimates and `source_coverage` records match the preceding
  copy-event snapshot exactly. Kernel body times in microseconds are GEMM
  1399.525954538329, GQA 448.3431869327951, GELU 67.9701942857143, and Sum 36.0492.
  GEMM/GQA's existing model limitations remain; unchanged timing is a regression
  check, not evidence that the new dependency pass feeds the default Program path.
- Staged dependency: GELU remains complete; Sum changes from limited to complete.
  WS examples remain explicitly skipped by this ordinary-stage scan.
- `abs-regcopy-bf16-67108864` elementwise smoke: dependency coverage complete.

The full 273-case dependency scan finished successfully in 780.46 seconds
(worker wall time; coverage timer: 770.94 seconds). It reports 94 complete and
122 limited ordinary cases, 36 explicitly skipped WS cases, and 21 entry/capture
failures. Relative to the preceding full scan with the 98-case copy overlay,
20 cases move from limited to complete, none regress in coverage status, and all
73 conditional-clear diagnostics disappear. All 293 recovered copy candidates
remain emitted, matched by endpoint/access identity, kind, scope and occurrence.
Report generation failures: zero. These are dependency-stage coverage results,
not full-catalog latency acceptance.
The 32 copy/projection native tests are included in the passing regression.
No NCU collection was performed. This validation precedes the checkpoint commit;
no push is part of this milestone.

Remote evidence root:

```text
/data/home/ang.gao/development/opaque-effects-20261023/
  repo/
  regression.xml
  effects-final.xml
  examples-dependency/
  examples-workload/
  examples-workload-before/
  examples-model/
  smoke-abs/
  full-dependency/
```

The ordinary dependency pass should retain structural order when an operation
has conditional accesses or an unprojected synchronization event. Replace the
transitive `NativeSummary.opaque` switch with explicit activation conditions,
access effects and localized interpretation gaps. Do not replace the switch
with another kernel-wide admission rule.

This proposal changes neither branch selection nor the WS routing contract.
Dependency and workload remain independent consumers of selected structure.
The default Program path and scheduler are outside this change.

## Observed behavior

The evidence view combines the 273-case coordinate-selection scan with the
subsequent rerun of its 98 copy-affected cases. It is not a new full scan.
There are 216 ordinary cases; diagnostic categories below overlap.

| Current reason | Cases | Actual source |
| --- | ---: | --- |
| Conditional access effects | 73 | 106 GEMM and 84 reduction endpoints use `conditional_read_write` |
| Operation guards | 63 | All 683 guard records are expression-level `lazy_branch` guards |
| Explicit synchronization not projected | 26 | 74 `tvm_storage_sync` endpoints; one of these cases also has three `ptx_wait_group` endpoints |
| Retained execution conditions | 30 | Loop, CTA, mixed thread coordinates, and incomplete attribution |
| Unknown operation effect | 1 | `tl.loop_break` in `topk-selector`, a control-flow effect |

No ordinary case currently reports `access_effect_unresolved`,
`scope_effect_or_activation_unresolved` or `loop_symbol_identity_unavailable`.
Their code paths still need explicit behavior rather than a blanket switch.

The implementation in `dependency_pass/ordinary.py` uses `opaque` in four ways:

1. `leaf` sets it for synchronization, unknown calls, expression guards and
   conditional accesses. A single flag also suppresses operand-value edges for
   every endpoint in that leaf.
2. `join` discards an otherwise known structural ordering if either summary is
   opaque, and suppresses issue-order edges. The result retains the flag through
   logical OR, so unrelated later statements are affected.
3. `visit` passes uncertainty into descendants of retained execution conditions;
   `union` propagates any opaque child into the parent.
4. `close_loop` receives no ordering when the body is opaque. Reported loop
   carries then also lose the structural order already present in the tree.

Read-only native probes on the copy-event checkpoint reproduced the following:

| Prefix before `B[0] = 1; use(B[0])` | B RAW result |
| --- | --- |
| None | Emitted with ordinary structural order |
| Numerical `if_then_else(p, A[0], A[1])` | Pending, `ordering_unresolved` |
| `tvm_storage_sync("shared")` | Pending, `ordering_unresolved` |

The numerical prefix does not access B. Its unknown numeric result therefore
does not explain the loss of B's order. The synchronization prefix similarly
does not erase the order of subsequent statements.

Two additional probes with reduction `clear=True` and `clear=False` both
produce the same `conditional_read_write` output and diagnostic. The inventory
currently assigns that mode without inspecting the flag. The real Sum case
contains a literal `T.bool(True)` clear operand. In contrast, the workload pass
already distinguishes the destination read using that flag.

## Proposed contracts

### Preserve the current producer and consumer boundaries

The selected structure continues to own sequence, loops, branch policy,
coordinate attribution and issuer participation. Its operation inventory owns
operation kind, operand roles, access geometry and the source locations of
effect selectors. It must not compute numeric accumulation results to describe
their access effects.

Add a small conditional-effect description to this inventory where needed:
an operand location, polarity and affected read or write effect. GEMM's clear
operand and reduction's clear operand should be described centrally, not
independently decoded by workload and dependency. Existing geometry should
remain one operand description, avoiding duplicate byte counts when one operand
has both read and write effects.

Both consumers may resolve the effect selector through the existing
position-aware `ExpressionResolver`, with their own query roots. Dependency must
not import workload results, legacy version inference or another evaluator.

### Distinguish order from activation and version replacement

Structural order applies when the relevant operations execute. An unknown
activation predicate does not make this order unknown. Participant intersection
still limits its applicability; concurrent thread branches are not serialized.

Use the existing regional frontiers and conditional qualification. A conditional
read contributes a read demand under its condition. A conditional write replaces
older versions only in the region, participant domain and condition where it
executes; otherwise older versions remain candidates. A conservative may-access
can add possible conflicts but cannot serve as an unconditional overwrite.

For example, `A=initial; if p: A=update; use(A)` retains `update` under p and
`initial` under not-p. Clearing `opaque` without retaining these conditions would
incorrectly discard `initial`. The existing `Conditions`, `qualify` and
`remainder` machinery already handles same-invocation conditional alternatives;
reuse it rather than building a second reaching-writer algorithm.

### Use position and invocation aware condition identities

A condition reference needs its owning source, contextual occurrence, operand
path, polarity and coordinate dependencies. Do not identify conditions by their
printed expressions or variable names alone.

Same-invocation then/else alternatives remain exclusive. Across iterations,
evaluate the source condition at its ordinal and the target condition at its
ordinal: for a distance d, retain `P(i)` and `Q(i+d)` separately. Do not treat
`P(i)` and `not P(i+d)` as contradictory merely because they refer to the same
source branch. Similarly preserve thread and CTA coordinates for each endpoint.

Retained conditions already known to be symbolic are not failed branch choices.
Examples include Mamba's `ss <= ll` and pooling bounds involving CTA plus element
coordinates. Incompletely attributed conditions keep their expressions and local
gaps; dependency does not select their first arm or simulate tensor values.

### Represent synchronization independently

An explicit synchronization call has a known position and issuer even before its
wait semantics are projected. Retain it in issue order and in a synchronization
inventory; do not turn its mere presence into unknown memory effects.

Existing data constraints before and after it remain analyzable. A full shared
thread rendezvous may add cross-participant ordering only through its own
interpreted scope and participation contract. `ptx_wait_group` requires its queue
and group semantics; it is not interchangeable with a CTA barrier. An unresolved
handoff remains a synchronization-specific gap and is not evidence that
disjoint issuers are ordered.

For this change, separating pending synchronization from ordinary data and issue
order is required. Implementing new wait-group protocols is a separate milestone;
the plan must not claim those diagnostics disappear just because data edges do.

### Keep unknown effects local and visible

Retain records containing source endpoint or scope, effect category, affected
storage/participants when known, and the missing interpretation. These records
describe limitations; they are not new Boolean admission gates.

An unknown access may affect version completeness or alias candidates without
removing known structural order. If an external operation's memory footprint is
unknown, do not invent its operands or claim a unique producer across it.
Preserve the known portion and label the potentially affected relationships.

`tl.loop_break` belongs to loop-exit/control semantics, not an unknown arithmetic
or memory call. Until interpreted, report uncertain continuation and loop-exit
state within that scope. Do not advertise complete loop analysis or reject the
entire kernel. Missing thread-domain facts remain participant-specific gaps.

## Implementation sequence

### Reviewed refinement: pure expression may-read union

The next slice is restricted to lazy `tirx.if_then_else` expression operands.
It does not implement structural branch activation or explicit synchronization.
The final scan contains 63 ordinary cases with 683 lazy guard records; guarded
endpoints are loads, scalar arithmetic, registered pure value calls and scalar
uses. No guarded memory writes were observed in this population.

1. Keep the structure inventory and workload pass unchanged. Resolve guard
   selectors through the existing position-aware ExpressionResolver, retaining
   loop/thread coordinates. Constant false means inactive; constant true removes
   that guard. Unknown/runtime/symbolic guards use the union of possible reads.
2. Restrict this policy to registered pure expression operations with read-only
   accesses. Unknown calls, side effects, collectives, conditional writes and
   access predicates retain their separate interpretation gaps. Do not promote
   an effect merely because its enclosing expression is a selection.
   The inventory currently stops at BufferLoad nodes: therefore also inspect
   their address operands for hidden effects. Reuse expression_children and the
   central pure-call classification, without evaluating indices. Nested memory
   reads without separate inventory endpoints, atomic/collective/unknown calls
   retain a specific local reason rather than being promoted to pure may-reads.
3. Mark potential reads and value uses explicitly as may-read facts. RAW and WAR
   constraints involving them are conservative, not assertions of actual memory
   traffic. Preserve original guards in reports. No true-arm-to-false-arm issue
   ordering is introduced; enclosing result/store remains unconditional unless
   it has its own guard.
4. Potential readers do not write or replace versions. Their union can constrain
   surrounding writes but cannot introduce a writer, or make an old writer
   disappear. Keep may-read provenance through loop export and relative
   candidates; do not incorrectly identify P(i) with P(i+d).
5. A supported numerical selection must no longer make unrelated later data or
   issue order opaque. Explicit synchronization and other opaque sources are not
   changed in this slice. Approximation policy is reported separately from gaps.

Tests cover reads in both arms, predicate reads, nested conditions, scalar-only
uses, constant arm selection, absence of sibling issue edges, unchanged output
writes, WAR, loop-export provenance, unknown/side-effect cases and unchanged
workload. Independent plan/code reviews precede frozen example and catalog checks.

Validation of the reviewed r3 candidate (2026-10-23):

- Focused checks: 57 passed. Dependency/workload regression: 252 passed in
  184.75 seconds. Independent code re-review found no remaining blockers.
- GEMM, GQA, GELU and Sum, plus the pipelined GEMM variant, completed staged
  dependency/workload runs and model runs. Model estimates and source-coverage
  records match the preceding accepted slice. Workload records also match after
  canonicalizing definition/protected-variable list ordering.
- ReLU (`relu-regcopy-bf16-67108864`) completed the dependency-stage smoke test
  with complete coverage and no dependency diagnostics.
- The full 273-case dependency scan finished: 114 complete, 102 limited,
  36 WS skips and 21 entry/capture failures; report failures: zero. Against
  the preceding accepted scan, 20 limited cases became complete, all 94
  previously complete cases stayed complete, and no coverage regressions
  occurred. Worker elapsed time was 948.66 seconds (coverage: 939.06 seconds).
  This does not claim that staged WS dependencies or
  explicit synchronization gaps have been resolved, nor that the default model
  path already consumes this staged dependency pass.

Frozen validation root on `tileops-jp`:
`/data/home/ang.gao/development/expression-read-union-20261023-r3/`.
The earlier r1 run predates the index-effect review fix; r2 had a test-construction
error corrected in r3. Only r3 is the current acceptance candidate.

### Next slice: explicit synchronization inventory and proposal

Read-only investigation of the completed r3 scan (2026-10-25) found 26 ordinary
cases with `synchronization_projection_pending`. These are not 26 unknown
mechanisms. The 77 normalized call occurrences comprise:

| Middle-IR call | Occurrences | Case scope |
| --- | ---: | --- |
| `tvm_storage_sync("shared")` | 68 | All 26 cases; recorded issuer is CTA |
| `tvm_storage_sync("shared", 3, 256)` | 6 | `topk-selector`; retained condition `tx < 256` |
| `ptx_wait_group(0)` | 3 | `gdn-prefill-recompute-w-u-from-A-bthd-tl-s8192` |

Counts are normalized operation sites, not dynamic execution counts. The six
counted barriers are the only sites in this inventory with nonconstant retained
activation predicates. Their participant domains must come from the selected
structure, not from the count argument alone.

The fixed TileLang source confirms the distinction:
`src/cuda/codegen/codegen_cuda.cc:1438` (`PrintStorageSync`) emits
`__syncthreads()` for the one-argument form and `tl::__sync_thread_partial(id,
count)` for the three-argument form. `src/tl_templates/cuda/common.h:623`
implements the latter using `bar.sync`. The scan's wait-group case contains
three `tl.tileop.async_copy` calls and no explicit commit-group operation site.
Its implicit submission/commit semantics need inspection before assigning wait
ownership; proximity or the matching count of three is not ownership evidence.

Current staged implementation records all these calls in
`ordinary.explicit_synchronization`, emits a pending diagnostic, and sets
`NativeSummary.opaque`. `join()` OR-propagates that flag and disables ordering
even for other accesses. Thus the first task is to represent supported sync
effects explicitly, not simply erase pending diagnostics or treat every sync
as completion of all earlier operations.

Proposed dependency-local design (direction independently reviewed; first-slice
contract refinements recorded below):

1. Decode a `SynchronizationFact` from the existing operation endpoint and its
   selected-structure context: mechanism, identity, expected participant count,
   actual participant domain, activation, loop axes and source occurrence.
   Reuse the shared expression queries; do not rebuild a structure tree or read
   workload output. Keep the original call as a synchronization endpoint.
2. Implement CTA rendezvous first. Preserve the incoming per-participant issue
   frontier and supported synchronous memory-completion frontier, then release
   only the participating continuation after the rendezvous. This creates a
   synchronization ordering basis across different participating threads; it
   must not rely solely on source/target participant intersection. Scope it to
   the source-supported memory semantics rather than just buffers named
   `shared`. Do not equate arrival with completion of outstanding asynchronous
   copies, TMA or WGMMA work, or arbitrarily assign a barrier latency.
   `project_conflict()` currently requires overlapping participants even when
   regional ordering could admit all participants: add a sync-scoped ordering
   basis rather than removing that requirement for ordinary program order.
3. Handle the counted form with the same representation, keyed by CTA, barrier
   ID and symbolic generation. Use the issuer domain (`tx < 256` in this scan)
   for membership; 256 is a threshold, not an identity or a domain description.
   Preserve loop-relative identities and partial participation. Different
   barrier IDs or generations must not be merged. Existing WS routing stays
   unchanged; this is not migration of WS handoff inference.
4. Handle async group waits separately after establishing the tile operation's
   commit semantics. Maintain per-issuer group ownership and symbolic ordinals;
   `wait_group(0)` discharges prior committed groups for those issuers, not all
   previous memory operations and not other threads' groups. It is not a CTA
   rendezvous. Missing ownership remains a localized interpretation gap, not a
   fabricated completion edge.
5. Replace synchronization-triggered aggregate opacity with explicit scoped
   sync effects and local unresolved records. Preserve independently known data
   and issue relations; only missing additional synchronization constraints
   remain pending. Do not remove other unknown-effect/condition handling in the
   same change. Preserve the existing compiler-behavior question for cross-loop
   shared WAW; do not silently broaden its policy while adding synchronization.

Tests must include disjoint writer/reader thread groups separated by a CTA
barrier, participants outside a counted barrier, reused IDs across iterations,
distinct IDs, loop entry/exit, and unknown activation/domain metadata. Negative
checks must establish that a CTA barrier does not complete an outstanding async
copy and that a wait-group operation does not synchronize unrelated threads or
memory. Test an unrelated later buffer relationship beside an uninterpreted
sync. Validate scope-boundary and relative-iteration records explicitly.

Review and validation order: review the fact/frontier contract, implement and
review CTA rendezvous, then counted rendezvous and group waits as separate
slices. For each accepted slice, run focused regression, all four examples,
an appropriate ordinary smoke case, then the catalog scan. Record residual
findings without post-scan hotfixes. No coverage target assumes that fixing
sync alone clears the other diagnostics in these 26 cases.

Semantic reference: [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html),
sections on `bar.sync` and `cp.async.wait_group`. Their synchronization scopes
and completion guarantees are distinct. This plan concerns explicit IR calls;
it does not depend on the separate NVCC-inserted-barrier open question below.
The fixed TileLang `src/transform/thread_storage_sync.cc:58` documents the same
separation: `ThreadSyncAfterWaitGroupInserter` inserts a shared storage sync after
an explicit wait-group when one does not already follow. It explicitly states
that `__syncthreads()` does not wait for outstanding asynchronous copies.

Independent plan review (2026-10-25) approved the direction and required the
following contract details before implementation:

- Event meaning: the synchronization endpoint's `start` represents arrival and
  its `completion` represents release. Prior issuer operations constrain arrival
  via issue order; separately classified synchronous memory effects constrain
  release via completion. Include pending reads (WAR), not just writes. Existing
  `_data_event()` denotes required data completion, including asynchronous copy
  completion, and must not serve as the synchronous-effect classifier.
- Ordering is pair-specific. A rendezvous witness includes its CTA, source
  occurrence, temporal coordinates, activation, participant domain and the fact
  that the source/target pieces straddle that instance. Only fully covered pieces
  may use `all_participants`. Split partial coverage where supported; otherwise
  retain the affected versions conservatively. Do not set a summary-wide
  all-participants flag: `remainder()` uses this basis to remove shared versions.
  Unknown membership or activation does not authorize version elimination or a
  new cross-thread edge. Ordinary common-participant order remains unchanged.
- Instance scope: a static barrier site does not order every iteration or every
  whole-loop exported may-access. Match occurrence and temporal coordinates;
  cross-boundary/relative relations additionally require explicit selectors.
  Unresolved pairing retains a local diagnostic. Keep the existing deferred
  cross-loop shared WAW policy ahead of synchronization projection.

The first implementation slice therefore inventories all recognized sync calls,
removes only their own aggregate opacity contribution while retaining unresolved
sync diagnostics, and interprets unconditional, fully attributed one-argument
CTA rendezvous with established instance pairing. Counted rendezvous and async
groups remain separate slices. No general regional or loop rewrite is authorized
by this plan. Add a negative test in which a post-barrier partial-participant write
must not erase an earlier version outside the established synchronization domain.
The reviewer performed read-only code/plan inspection, not implementation tests.

#### CTA first-slice implementation

`dependency_pass/synchronization.py` now owns explicit synchronization facts and
pair-qualified rendezvous witnesses. It derives sequence paths and symbolic loop
frames from the existing selected tree; it does not solve WS protocols or create
another source parser. `ordinary.py` consumes these witnesses and emits explicit
arrival/release relations. Counted barriers, group waits and unmatched loop frames
retain local diagnostics without contributing synchronization-wide opacity.

The first completion classifier admits scalar loads/stores and tile fill, not
generic copy, async copy, TMA or matrix operations. A required data-completion
edge remains distinct from completion guaranteed by a thread barrier. The new
path does not infer physical async completion from source position.

Code review found an important frontier counterexample: W0 by thread 0, barrier,
then W1 by thread 1 and R by thread 2 at the same address. W1 and R are unordered;
the barrier orders W0 before both, but does not make W1 the unique reaching writer.
The initial implementation incorrectly used the rendezvous witness for version
elimination. This was corrected by separating conflict ordering from
`compose(..., version_ordering=...)`: the new witness adds constraints, while
version elimination and issue-frontier maintenance retain their prior ordering
policy. Both writers survive in the regression test. This supersedes any earlier
suggestion that pair-qualified rendezvous alone authorizes shared-version killing.

Independent code re-review approved this correction and reproduced both surviving
writers with a local object probe. Native validation uses the frozen root
`/data/home/ang.gao/development/ordinary-sync-20261025-r3/`: 59 focused tests passed
in 1.41 seconds, and 265 dependency/workload regression tests passed in 246.47
seconds. Four primary examples and pipelined GEMM completed dependency, workload
and model runs; model estimates/source coverage and canonical workload records
match the preceding accepted slice. Staged WS examples remain deliberately
skipped, while GELU/Sum remain dependency-complete.

The Argmax CTA smoke case completed with diagnostics: its barrier is interpreted,
with 13 arrival-order, 8 memory-release and 16 release-order constraints. Its 142
operation endpoints in other loop frames remain recorded under one localized
scope-boundary diagnostic; existing scalar/control gaps are not claimed solved.
The full 273-case dependency scan finished under `full-dependency/`: 114 complete,
102 limited, 36 WS skips and 21 entry/capture failures, with no report failures
or coverage regressions. Worker elapsed time was 855.22 seconds. r1 contained a
test constructor error, and r2 predates the
frontier fix; neither is final acceptance.

### Explicit-stride coordinate mapping: isolated follow-up

The next slice changes only dependency access normalization. Explicit strides
are storage-map metadata, not a reason to reject logical coordinates outright.
For the same view, coordinates may be compared when their storage map is
injective over the declared shape. Existing storage/view identity checks remain.

The first implementation supports positive literal strides and shapes, a constant
element offset, and accesses within the declared coordinate domain. Sort the
non-singleton dimensions by stride. Starting with span zero, require each stride
to exceed the address span of all smaller-stride dimensions, then add
`(extent - 1) * stride` to the span. This sufficient condition covers contiguous,
padded, transposed and one-dimensional strided layouts; it is not a complete
injectivity solver. Unknown, zero/negative or potentially overlapping mappings
remain local diagnostics. No cross-view equivalence is inferred.

Compact-layout behavior is unchanged. Logical coordinates stay symbolic;
strides are not used to multiply work or enumerate iterations. Loop-carry event
projection, loop-exit aggregation and structure/workload passes are out of scope.

Acceptance: independent plan/code review; native positive/negative access-map
tests (including out-of-bounds access and different views sharing storage);
dependency/workload regression tests; primary examples before catalog smoke;
L1Norm/Softmax smoke; then a new frozen 273-case dependency scan compared with
`ordinary-sync-20261025-r3`. Record the remaining diagnostics without extending
this slice to fix them.

Independent plan and code reviews approved this bounded implementation. Native
validation at `/data/home/ang.gao/development/stride-mapping-20261025-r1/`
passed 29 access-map tests (0.78 seconds) and 278 dependency/workload regression
tests (212.20 seconds). The four primary examples plus pipelined GEMM retain
their dependency summaries/diagnostics, canonical per-operation workload,
model estimates and source coverage. These staged tests do not claim WS
dependency migration: the existing WS skip remains.

Both L1Norm and Softmax smoke cases now have complete dependency coverage with
no local diagnostics (previously limited by loop-exit footprints). The frozen
273-case full dependency scan finished successfully in 877.58 seconds (coverage
timer: 869.69 seconds): 120 complete, 96 limited, 36 WS skips, 21 entry/capture
failures and zero report failures. No case regressed in execution or coverage
status. Six cases became dependency-complete: GDN recurrence-partials reduction,
InfNorm, L1Norm, L2Norm, LogSoftmax and Softmax. Loop-exit footprint diagnostics
were removed from 36 cases (86 to 50); 30 of those retain other limitations.
Data-event projection remains pending in 92 cases. These are staged dependency
coverage figures, not end-to-end latency acceptance. No follow-up fixes were
made from the scan findings.

### Retained ordinary-branch exits (2026-10-26 plan)

This slice consumes the selected structure without changing scenario selection,
workload, WS routing, synchronization protocols or relative-carry projection.
It removes the inference that an unselected ordinary condition makes its entire
surrounding sequence unordered. Unknown operation effects, unsupported structure
and unresolved physical participation are not silently reclassified as known.

Each arm is summarized independently. A known uniform choice retains the existing
condition-qualified algebra. Other retained ordinary choices export the union of
possible reads, writes and issuer frontiers, with an explicit optional-execution
fact. Such a write remains a dependency source but cannot unconditionally kill an
incoming version. An absent else arm is an identity transfer. No dependency is
created between alternative arms merely because they are visited in order.

Optionality belongs to the frontier facts and survives nesting and loop exports.
It is separate from geometric uncertainty, operation completion semantics and
participant ordering. Optional covers must not remove old read/write/issue
frontiers, and optional writers must not become mandatory nearest loop producers.
Candidate and event reports expose the possible-execution status; affected
outgoing event constraints are conservative. Unknown condition values remain in
the structure/query diagnostics, not an aggregate ban on ordering.

In particular, a predicate depending on runtime per-thread data is not assumed to
be one CTA-wide Boolean choice: opposite arms can be active on different threads.
The explicit participant-partition path remains unchanged. This slice adds no
new predicate solver and no DSA-specific copy interpretation.

Acceptance requires independent plan/code reviews, branch-transfer counterexamples
(optional overwrite, partial writes, missing else, nesting, private/shared
participation and conditional loop writers), four primary examples plus pipelined
GEMM, dependency/workload regressions, ordinary branch smoke cases and the frozen
273-case dependency scan against stride-mapping-20261025-r1. Final scan findings
are reported, not repaired in this slice.

Independent plan and code reviews approved the implementation. The final frozen
source is under `/data/home/ang.gao/development/branch-exits-20261026-r3/`.
It has the same Python product source as r2; r3 adds one partial-overwrite test.
r3 passed 46 focused tests in 0.66 seconds. r2 passed the 287-test dependency and
workload regression suite in 207.89 seconds. The four primary examples plus
pipelined GEMM have unchanged dependency summaries/issues, canonical workload
records, model estimates and source coverage relative to stride-mapping-r1.
An independent local transfer-algebra check passed 11 tests.

r1 had two incorrect fixture expectations, corrected without product changes:
an optional-arm issue bypass passes through the mandatory condition-evaluation
node rather than requiring a direct edge; `flags[thread_id]` belongs to unresolved
physical participation, whereas a per-thread local `flags[0]` exercises ordinary
runtime choice. Both boundaries now have explicit tests.

In smoke validation, Argmax ordering-unresolved records decreased from 232 to
zero and AvgPool1D from four to zero. Neither case is claimed fully covered:
relative-carry projection and other pre-existing gaps remain. AvgPool1D now
exposes two directionless cross-arm shared candidates and the intentionally
deferred cross-loop shared WAW, instead of hiding them behind aggregate opacity.
Whether a coordinate-attributed branch can use a stronger thread-coherence
classification remains a separate follow-up; no new predicate solver was added.
The r3 frozen 273-case dependency scan finished under `full-dependency/` in
931.13 seconds (coverage timer: 921.29 seconds): 121 complete, 95 limited, 36 WS
skips and 21 entry/capture failures, with zero report failures and no execution
or coverage regressions. `rope-position-ids` became dependency-complete.
Ordering-unresolved candidates decreased from 2,409 in 29 cases to 305 in three
cases (TopK selector 301, MoE align count three, MoE align small one). Emitted data
candidates increased from 2,746 to 4,532. Execution-condition projection
diagnostics were eliminated, without claiming the original predicates are known.
Remaining branch-cross-thread diagnostics contain 110 candidates in ten cases;
deferred cross-loop shared WAW contains 130 candidates in 32 cases. Their
appearance is not evidence of a kernel defect. No further implementation changes
were made from these scan findings before checkpointing this slice.

### Open question: NVCC synchronization under expression conditions

Extend the existing compiler-synchronization question (cross-loop shared WAW)
to pure conditional expressions containing memory reads. Determine whether,
and under which exact conditions, NVCC/ptxas introduces, removes or moves barrier,
fence or wait instructions; distinguish these from predication, branches and
hardware scoreboarding. A branch or predicated load is not itself a barrier.

Compare identical per-thread arithmetic with local/register, global and shared
operands; uniform and thread-varying conditions; nested choices and loop boundaries.
Record TileLang/TVM revision, CUDA toolkit, target, flags, generated CUDA, PTX and
SASS. Separate synchronization already inserted by TileLang from later compiler
changes. Include the existing shared WAW probe as a baseline.

Current evidence is CUDA-codegen only: a two-load choice emits an if/else and a
temporary result; selected zero-fill load patterns have predicated-load lowering.
No NVCC/PTX/SASS experiment has yet been performed for this question. The may-read
dependency policy does not assume an answer and must not add barriers based on it.

### 1 Establish effect and condition contracts

Define the minimal inventory extension for conditional operand effects and the
dependency-local condition reference. Keep source identities and geometry stable.
Add focused tests for known flags, symbolic flags, conditional stores, nested
expression guards and untouched unrelated buffers. Review this contract before
implementation; do not begin by deleting `opaque` everywhere.

### 2 Connect ordinary operation effects

For GEMM and reduction, the destination is always written when the operation
executes; its old value is read only when clear is false. Resolve constants and
preserve symbolic selectors. For numerical lazy expressions, retain guarded
reads and def-use edges without making both arms unconditionally execute.
An unconditional enclosing store remains unconditional.

Extend the data-event projection contract to these registered tile operations
using the same separation established for copy: required data completion is not
proof of compiler synchronization. Otherwise removing `opaque` merely exposes
the next generic call-at-boundary check. Keep workload values unchanged and
check that conditional effects are not double counted.

### 3 Separate synchronization and local gaps from structural order

Remove the OR-propagated summary switch. Make sequence composition, issue
frontiers and operand edges consult the relevant conditions/participants rather
than unrelated diagnostics. Preserve pending synchronization and unknown-effect
records in reports. Existing cross-loop shared WAW deferral remains unchanged.
Do not add new WS handling or generalized wait-group interpretation in this slice.

### 4 Consume retained execution conditions across scopes

Qualify same-invocation alternatives and lift their conditions onto relative
iteration coordinates for loop relations. Preserve the structure pass's loop,
CTA and mixed-thread facts. Bound or simplify conditions using existing expression
and range services; do not enumerate all iterations or invent unknown numeric
results. Unresolved activation remains explicit, with conservative may-accesses
and without unconditional version replacement.

Relative event projection has its own existing gap and must be recorded separately
from conditional activation. This milestone may establish conditional candidate
relations without claiming every candidate already has a backend event edge.

### 5 Review and validate the complete slice

Each implementation slice receives plan review and code review before integration.
Run targeted native tests, the four primary examples, an elementwise smoke case,
then the full 273-case dependency scan. Also compare workload reports after any
shared inventory changes. Final acceptance categorizes remaining findings without
post-scan hotfixes.

## Acceptance criteria

- A numerical selection or synchronization involving A cannot erase a later
  established B write/read dependency or its issue order.
- Known clear flags yield exact operand effects; symbolic clear flags preserve
  conditional reads and do not trigger kernel-wide blocking.
- Lazy arms are not serialized, eagerly evaluated or treated as unconditional
  work. Predicate calculations and their value dependencies remain represented.
- A conditional write does not remove the entry version on its inactive path.
- Offset and modulo loop relations retain both endpoint conditions, including
  opposite branch arms in different iterations.
- Shared and private storage preserve their different participant semantics;
  overlapping participant sets do not imply an all-thread rendezvous.
- Explicit waits remain visible even if their extra constraints are not yet
  interpreted; unknown effects remain diagnosable and localized.
- The 293 copy constraints recovered in the preceding slice remain emitted.
- Four example latency outputs and existing semantic-limitations reporting do
  not regress. Separate staged WS skips are not counted as solved dependencies.
- Report conditions and affected-relation diagnostics are machine readable. A
  coverage gain must reflect interpreted relations, not deleted diagnostic names.

## Source and evidence references

Relevant implementation: `semantics/access_descriptions.py`,
`semantics/dependency_pass/ordinary.py`, `regional.py`, `transfer.py`,
`geometry.py`, `loop_closure.py`, `event_projection.py` and `reporting.py`.
Existing regional tests in `tests/test_dependency_transfer.py` already cover
conditional alternatives and guarded version subtraction.

Evidence on `tileops-jp`:

```text
/data/home/ang.gao/development/coordinate-selection-20261023-r4/full-dependency/
/data/home/ang.gao/development/copy-data-events-20261023-TuNoiH/scan-copy98/
```

Copy-event results and versions are recorded in
[Copy data-event coverage](dependency-copy-event-coverage.md). This investigation
used read-only report inspection and native in-memory probes; it did not modify
parser implementation or rerun a full catalog scan. The first slice is now approved;
the broader acceptance criteria remain the final target, not current completion claims.
