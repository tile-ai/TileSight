# Structured semantic analysis plan

Status: Development nodes through Step 4b2, mechanical extraction, report presentation closure and Step 5 read-only acceptance have passed independent review within the documented scope. No implementation, test or case changes were made during final acceptance. Remaining validation and capability limits are recorded in `validation.md`.
This plan separates structural extraction, contextual interpretation,
and TileSight emission while retaining one semantic analysis implementation.

## Baseline and scope

Development starts from adapter commit
`f49143189804f8c1864e506fee53d7037b10078d` on branch
`refactor/structured-semantics`, with TileSight pinned to
`75428c41b7a1127497151a3db4316a1223d342cf`.
The input remains the IR captured after TileLang `PipelinePlanning`.
The output remains the official `KernelBuilder` / `Program` representation,
consumed by `analyze()`. Device launch facts continue through the existing
capture interface. This work does not restore a high-IR path, introduce a
second parser, or replace Program analysis with a custom scheduler.

The fixed TileOPs catalog contains 273 cases at TileOPs commit
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`. The baseline scan using TileLang
0.1.12 completed with 148 latency results, 119 refusals, and 6 build failures.
These are case counts, not counts of supported operators. The baseline receipt,
per-case results, and environment identity must accompany comparisons; results
from different compiler environments must not be presented as regressions.

The immediate scope is the common interpretation of structure, conditions,
indices, thread participation, accesses, and tile operations. Refactor related
code as part of this work, rather than adding more independent special cases.
The scan identifies the following first blockers for planning:

| Category | Cases | Treatment |
|---|---:|---|
| Index and access representation | 45 | Shared context and access contracts |
| Conditional structure | 22 | Structured branches and scoped state |
| Parallel and thread participation | 10 | Explicit execution domains |
| Operation and math semantics | 12 | Central rules with explicit effects |
| Layout and type conversion | 9 | Preserve facts and check target support |
| Symbolic and context-dependent workload | 4 | Separate follow-up fixes |
| Device kernel ownership | 14 | Outside this refactor |
| Failures surfaced by backend analysis | 2 | Separate diagnosis and fixes |
| Lowering and construction failures | 7 | Outside this refactor |

The first five categories total 98 cases. They guide test selection, not a
promise that all 98 will become supported. Removing one blocker may expose
another, including limits of the official Program interface. Known kernel
errors remain failures; do not replace their configurations to inflate coverage.

## Analysis stages

```text
Planned TIR
  -> structural tree with expressions and source references
  -> recursive contextual interpretation
  -> semantic operations, accesses, workload, and state relations
  -> target capability checks and Program emission
  -> official TileSight analysis and existing report paths
```

### Structural extraction

Represent sequences, loops, branches, and operation sites explicitly. Retain
declarations, lexical bindings, attributes, and thread bindings in their scopes.
Preserve loop bounds, conditions, and index expressions without prematurely
selecting branches or compressing accesses into rectangular tiles.

Each node has a deterministic identity within the captured function and a
source reference to its TIR location. Python spans are supplementary when
available. These identifiers provide traceability within a snapshot; they do
not claim cross-lowering correspondence. An operation site records its call or
store syntax; its effects and workload are interpreted in the next stage.

### Contextual interpretation

Use one expression and context service for conditions, indices, and workload.
The context distinguishes scalar bindings, CTA coordinates, temporal loop
domains, logical element domains, physical thread domains, path predicates,
buffer aliases, and state versions. Do not infer these roles from variable or
kernel names.

Process outer scopes before their children, with explicit exit-state handling:

| Structure | Interpretation and exit |
|---|---|
| Sequence | Visit in source order; each child receives the preceding exit state. Source order alone does not impose completion order on asynchronous operations. |
| Loop | Resolve bounds under the parent context, bind its domain, visit the body, and summarize iteration-carried state and exits. Preserve symbolic recurrences when exact evaluation is unnecessary. |
| Branch | Fork contexts using parent predicate intersected with the condition or its negation; merge exits conditionally without leaking assignments between arms. |
| Operation | Resolve inputs, access relations, participation, workload, and state effects under the accumulated context. |

Nested thread predicates intersect the current thread domain, not the full CTA.
A thread-dependent branch is not automatically warp specialization: retain its
participation semantics first, and infer roles only from supported structure.
Logical element iterations and physical threads must not be counted twice.

Do not rebuild graphs per thread, loop iteration, or CTA. Preserve symbolic
domains and use the existing work-group mechanisms where supported. Do not
expand the separate context-dependent workload project under this refactor.

Unknown tensor contents matter only when required to determine structure,
workload, relevant accesses, or dependencies. Accept explicit input bindings
through the existing interface. If necessary facts remain unresolved, refuse
with the expression and missing inputs; do not silently assume a branch or a
workload. A finite domain with unsupported target representation is a different
failure from an unknown value.

### Access and operation contracts

Keep source buffer identity, storage scope, alias relation, index mapping,
execution domain, access predicate, dtype, access mode, and value version
together. Conditional writes preserve the old value on the unselected path.
Track RAW, WAR, WAW, and iteration-carried relations as justified by these facts;
do not manufacture dependencies from spelling or discard them to satisfy the
backend.

Distinguish executed access count, unique footprint, cache reuse identity, and
useful versus executed arithmetic. A masked operation does not justify scaling
all resource costs by the same fraction. Noncontiguous or overlapping views
must not silently become independent tensors with invented cache identities.

Operation rules declare supported syntax, operand roles, effects, workload
rules, and rejection conditions. Retain the existing supported operations first;
add new families only with their own semantic and target-support tests. Unknown
calls with possible effects must not disappear as empty synchronization fences.

### Program emission and inference ownership

The normalized semantic result is the only input to target reduction. The
emitter must not reinterpret raw TIR or maintain a second branch evaluator.
TileSight remains responsible for timing, cache analysis, and scheduling.

The normalized relation contract must retain the following information across
`program.py` and `emit.py`, rather than reducing every relation to an untyped
`(source, target, distance)` tuple:

| Field | Required meaning |
|---|---|
| Endpoints | Stable source and target operation IDs, with issue/start or completion event kinds |
| Iteration | Owning loop scope and iteration distance; reject unsupported cross-scope relations |
| Delay | Required lag, its units and evidence, or an explicit default-completion rule; never invent a cost |
| Kind | RAW, WAR, WAW, carried state, issue order, synchronization, or storage reuse |
| Applicability | Owning structural scope, path predicate and participation domain |
| Ownership | Proven by the adapter, represented by declarations for official inference, or explicitly emitted |
| Provenance | Source node references and the rule that established the relation |

Event kinds are semantic distinctions, not new timing estimates. Preserve them
until a documented target transformation can express them. If the official
interface cannot represent the required event, condition, lag, or scope, return
a target-capability refusal. Tests must inspect the emitted relation, not only
its existence. Step 1 moves the existing tuple representation unchanged; later
steps replace it with this contract, with no claim that the move alone fixes
its expressiveness.

Before emitting additional relations, classify them as supplied explicitly,
represented by buffer/state declarations, or inferred by TileSight. Explicit
constraints supplement rather than disable official inference. Test the
combined graph for representative cases; do not assume duplicate constraints
or a new buffer name resolves a semantic conflict.

| Relation | Adapter proof | Official inference and explicit supplementation | Conflict exit |
|---|---|---|---|
| Same-iteration value flow | Resolve read/write identities, overlap and unique reaching writer | Use official ordinary-buffer flow only where its writer assumptions hold; add only independently justified missing constraints | Refuse if ordinary-buffer inference would select the wrong writer |
| Carried state and multiple writes | Identify versions, initial state and loop distance for register or shared storage | Use supported carried declarations and explicit relations where representable; retain physical storage identity separately | Do not use `window_offset` as a data-dependence substitute; refuse unsupported versioning |
| Shared slots and multiple consumers | Establish acquisition, reuse distance and all consumers that must release a slot | Use official lifetime/slot rules only after proving they cover every consumer; supplement supported release constraints | Refuse if safe reuse cannot be expressed without changing the storage contract |
| Actor issue order | Prove the participating thread domain and required issue sequence | Delegate supported actor issue ordering; emit completion order only when source semantics require it | Do not turn issue order into completion order or group incompatible roles |
| Engine resource order | Resolve each operation's engine and the resulting actor resource usage | Account for the engine-induced fixed ordering generated by the official builder | Refuse incompatible actor/resource declarations; do not assume an explicit edge removes automatic order |
| Explicit synchronization | Prove participants, events, generations and scope | Emit supported event relations in addition to applicable inferred flow | Refuse unrepresentable synchronization; never delete conflicting automatic edges to obtain a result |

Different logical versions are not automatically different physical buffers or
cache objects. Explicit edges cannot remove incorrect automatic edges. A
conflict requires a faithful declaration change or a refusal, not a weaker graph.

Move copy-mechanism selection currently performed in `emit._engine()` into the
semantic/target-normalization stage. Record evidence and any retained inference
there. The emitter consumes a resolved mechanism; it must not independently
guess a per-copy mechanism from kernel-wide instruction families. Preserve the
current behavior during Step 1 and test any later mechanism changes explicitly.

The current official access interface has representational limits. A known
gather or strided relation does not automatically become a supported Program
access. Preserve the semantic result and issue a target-capability refusal
when it cannot be represented faithfully. Do not fork or patch TileSight in
this work.

## Module boundaries

Keep the public `translate()` entry point as a thin orchestrator. Move related
implementation into a small `semantics/` package under `tilesight_for_tilelang`:

| File | Responsibility |
|---|---|
| `contracts.py` | Tree, context, access, effect, and normalized result definitions |
| `structure.py` | TIR traversal and source references without semantic flattening |
| `context.py` | Shared expression evaluation, domains, scoped state and joins |
| `loops.py` | Scoped private-scalar loop transitions and recurrence proofs |
| `operations.py` | Operation mapping and effect/workload rules |
| `accesses.py` | Access coverage proofs and common read/write projections |
| `analyze.py` | Recursive interpretation and normalized semantic result |
| `program.py` | Reduction to the neutral tile representation consumed by `emit.py` |
| `collector.py`, `provenance.py` | Ordered source events and immutable occurrence/transformation evidence |
| `target.py`, `emission.py` | Target projection, actual operation identities and shared report attribution |
| `protocols.py` | Finite synchronization and compiler-plan proofs, using official dependencies |

Move existing neutral dataclasses into the central contracts module rather than
duplicating them. Avoid a configurable plugin framework or generic compiler
infrastructure. Update imports without changing public profile APIs. Reports,
diagnoses, and joint analysis must consume the same emitted Program and its
provenance, not run an alternative translation.

The final module extraction is mechanical after the semantic gates pass:
the interpreter and its address-normalization helpers move to `analyze.py`;
role composition, iteration-window normalization, state-version projection and
target preparation move to `program.py`. `translate.py` retains the public
entry and any deliberate compatibility imports, not a second implementation.
No behavior fix is hidden in this move. Test the same frozen inputs before and
after extraction; behavioral findings receive their own development review.

## Implementation and review gates

| Step | Deliverable | Gate before proceeding |
|---|---|---|
| 0 | Independent review of this plan; fixed baseline receipt and test results | Resolve design blockers; record known baseline failures separately |
| 1 | Central contracts and behavior-preserving module extraction | Existing supported cases retain results; import and API tests pass |
| 2 | Structural tree and shared scoped context | Nested sequence/loop/branch tests; stable source references; no branch-state leakage |
| 3 | Unified accesses, participation and existing operation rules | Index, mask, alias, counting, state and effect tests; no silent dropping of calls |
| 4 | Program reduction and integration | Official inference/explicit relation tests; model, joint and reports consume one result |
| 5 | Read-only final acceptance on the fixed catalog | Per-case comparison, discrepancy classification and final independent review |

Each step receives an independent implementation review before the next step.
During migration, replace one responsibility at a time; do not keep the old
parser callable as a permanent oracle. Compare with frozen baseline artifacts
and independent expected semantics. Any broadened scope requires an explicit
plan update and review.

Complete targeted case recovery within the applicable development steps. Each
completed node, including substeps, requires independent review before the next
node starts. Freeze the implementation before Step 5. Final acceptance may run
tests, compare artifacts, diagnose differences and record findings; it must not
modify implementation, test expectations or case configurations. Findings that
require code changes become separately planned and reviewed development work,
not repairs hidden inside acceptance.

Step 2 is split into two reviewable batches. Step 2a extracts the structural
tree, routes recursive traversal through it, and centralizes the existing
expression evaluator without changing interpretation. Step 2b introduces scoped
branch state, thread-domain intersection and loop exit handling. Complete the
Step 2a parity checks before changing these semantics. Source references must
subsequently propagate to normalized operations; collecting them on tree nodes
alone does not complete provenance integration.

Step 2b is implemented incrementally. After thread-domain correction (2b1),
batch 2b2 isolates branch expression state. Each reachable arm starts from the
same parent snapshot, including recorded analyzer ranges. Immutable lexical
bindings stay in their scope; mutable scalar facts are joined using the
condition evaluated before either arm. A missing else preserves the incoming
state. Equal known values remain known; different known values retain a
conditional expression. A value undefined on a reachable path is marked
unresolved and refused only if a later analysis needs it. Child analyzer facts
must not leak into siblings. Element statements interpreted after flattening
retain their own expression context instead of reading the last arm's state.
This does not add support for arbitrary data-dependent control flow, change
TileSight dependencies, or repair general scalar recurrences.

Only proven single-element, thread-private `local.var` values enter this scalar
join. Shared/global memory, arrays and atomic results do not. Track writes
separately from known values: an unsupported update invalidates the old fact;
it is not an unwritten path. Existing explicitly recognized loop-counter sites
remain under their current rule until 2b3; other loop-carried self-updates must
not retain a stale constant. Every delayed element store captures its own
context, and all analyzer range binding goes through the replayable service.
These boundaries were required by the independent 2b2 design review.

Batch 2b3 will separately define loop exits: zero iterations preserve entry
state; proven recurrences can have symbolic summaries; unsupported carried
updates cannot escape as last-visited-iteration facts. Its implementation must
also distinguish lexical loop variables from mutable scalar state, and avoid
per-iteration graph expansion. Do not claim loop exits are fixed by 2b2's
branch isolation.

### Loop state implementation boundary

Step 2b3 replaces the traversal-global counter shortcut with a scoped loop
state transition. It does not add a second interpreter or enumerate iterations.
The statement tree identifies potential private-scalar writes, including writes
inside nested scopes; the shared context evaluates their values. Public entry
points, Program scheduling and cost models remain unchanged.

For a temporal loop, resolve its bounds in the entry context and fork a body
context. A zero-trip loop preserves the entry without visiting its body. Bind
the iteration range only in the child context. Lexical bindings and analyzer
ranges do not escape; only explicitly summarized mutable state returns to the
parent. A write that cannot be summarized must not silently preserve a stale
entry constant. A proven one-trip loop can directly interpret its single
iteration from the entry state; it does not require a recurrence proof.

The initial supported recurrence is a single unconditional private-scalar
update `x = x + c` or `x = x - c` per temporal iteration, where `c` is an integer
constant, the initial value is known, and there are no other writes to that
scalar anywhere in the loop body. A proof records the owning loop and source
operation rather than keeping a global list of stores to skip. Before the
update, iteration `k` sees `x0 + (k - start) * delta`; after the update it sees
one additional delta. The store remains part of source-order state evaluation.
For a constant positive trip count `n`, the exit is `x0 + n * delta`. All reads
and writes use the same scalar index and predicate checks introduced in 2b2.
The scalar must not escape by address to a call with unproven effects. A single
syntactic write inside another loop or a conditional is not an unconditional
once-per-iteration update.

This recurrence proof supports matching `int32` or `int64` scalar and loop-index
types. Other type combinations receive an explicit refusal rather than an
implicit widening or a compiler type error. The generated signed delta must
also fit that type. Only actual allocations are local
storage: `AllocBuffer` and block allocation lists. A `DeclBuffer` view of existing
storage does not suppress that storage's loop-exit update.

The address-escape check conservatively follows lexical bindings by variable
identity, with cycle detection. It distinguishes a captured scalar value from
its storage address; this is not general alias or call-effect analysis.
Calls nested inside otherwise discarded evaluated expressions are explicitly
refused instead of silently losing their effects.

Other potentially written scalars start with an unknown loop-entry value for
the generic iteration. A dominating overwrite can establish a known value
before use. For a constant positive trip count, a known body-exit expression
can be specialized at the final iteration; an unresolved value remains unknown
and fails only if needed. This covers constant overwrites and expressions of
the loop index without treating one traversal as execution of the whole loop.
Unwritten state remains unchanged. Coupled recurrences, conditional updates,
multiple updates, atomics, shared/global state, aliases and general dynamic trip
counts are not proven by this rule. Existing CTA-dependent trip-count handling
remains available for workload; it does not authorize an invented scalar exit.

Nested loops use the same entry/body/exit protocol recursively. Independently
initialized inner state can be summarized without a depth limit. A scalar
carried through several nested loops is not assigned a closed form unless the
composed transition is proved; otherwise it remains unknown. Parallel lanes
are not temporal iterations and must not use a last-lane value as shared exit
state. If a parallel loop is not handled by the existing elementwise path and
contains control-scalar writes, this batch explicitly refuses that state
pattern rather than applying the temporal-loop rule. Its general participation
and state semantics remain part of Step 3.

Two existing loop helpers must obey the same scope boundaries. A slot-selection
loop may collapse to one selected body only when all guards have the same
selector, its membership in the loop domain is proved, and the selector is
invariant throughout the original loop. It cannot depend on the loop variable,
mutable scalars written by any selected body, or storage subject to unproven
write effects. Otherwise it remains a loop or receives an explicit refusal.
Element-loop flattening skips empty
domains and uses a fresh normalized lane variable for a nonzero lower bound;
it must not encode `i -> i + start` as a recursively applied self-substitution.

Permanent tests cover zero and one iteration, nonzero lower bounds, reads on
both sides of an update, constant overwrites, conditional and multiple updates,
unknown values used and unused, nested scopes, malformed scalar accesses and
slot-selection proof failures. Include a selector modified by the selected
body, nested repeated writes, consecutive loops updating one scalar, and exit
expressions that must not retain an inner loop variable. A large trip-count
test checks that traversal
and emitted structure do not grow with the iteration count. Validate the
existing examples and the full catalog with a recorded fixed hash seed.
Review this boundary before implementation; review the implementation and
result comparison before proceeding to the access contracts.

### Address argument correction gate

The first Step 2b3 result review found a false escape classification: a barrier
call can return `handle` while consuming an integer phase by value. Return type
does not establish address-taking semantics for any argument. Preserve the
first scan as evidence and review this correction before changing code.

Replace the return-type heuristic with explicit argument semantics. A tracked
storage pointer, including a proven lexical alias, is an address regardless of
the callee's return type. For buffer loads used to construct an address, only
the address operand of the recognized `tirx.address_of` primitive establishes
address-taking. Existing pointer-valued arguments of access-pointer primitives
remain covered by storage identity. Do not interpret unknown calls as pure:
the operation visitor still refuses unsupported calls, including nested calls.
This change neither allows new barrier semantics nor weakens loop-state checks.

Permanent tests must contrast a directly loaded integer phase and a bound phase
with an actual `address_of` operand; both return-type directions must be covered.
Recheck direct pointer arguments, lexical aliases, alias cycles and nested
unknown calls. Acceptance requires the full test suite, a fresh fixed-seed
catalog comparison, and independent code and result reviews. The three false
escape cases should reach their actual supported-analysis boundary, not receive
a fabricated scalar value. Do not modify case configurations or expected times.

## Validation and acceptance

Permanent tests must cover nested thread predicates, branch-local assignments
and merges, loop-local bindings, carried values, overlapping accesses, repeated
reads, masked writes, logical-versus-physical participation, effectful calls,
and unsupported Program representations. Test properties and expected facts,
not only final latency or equality to the old parser.

Include the observed shared-state recurrence (initialize shared state outside
the loop, read it, then update it for the next iteration) in storage-neutral
carried-state contract tests. Its end-to-end kernel repair remains a separate
case-level task; its location among backend-surfaced failures must not cause
the new semantic contract to recognize only register-carried state.

For GEMM, GQA, GELU, and Sum, verify the model entry point and generated JSON,
HTML, CSV, and Perfetto outputs supported by the current release. Verify the
joint path with valid existing observations and its rejection of mismatched
observations. Reuse observations only when capture identity still matches; an
unavailable valid observation is an outstanding validation item, not a pass.
Do not collect GPU measurements merely to test this structural refactor.

Run `python -m pytest tests` and the fixed catalog through
`python -m tools.tileops_cases.run coverage` in the recorded environment.
Compare all 273 statuses and all previously successful cases. No unexplained
loss of coverage, dependency, workload, provenance, or report fields is
acceptable. Numerical corrections require semantic evidence and a documented
reason before expectations change. Performance checks record parser time on
the same inputs and environment, including checks against iteration-sized
graph expansion.

Separate refactor regressions from baseline failures. Baseline failures do not
become passing tests by deletion, broad exception handling, or relaxed checks.
Publish one current validation summary with the fixed versions and test scope;
keep detailed run artifacts outside the design documentation.

## Temporary development guards

Follow the `dev_guard` convention in [Development](../CONTRIBUTING.md#temporary-development-guards).
Temporary snapshot parity checks belong in `tests/dev_guards/`, use
`test_dev_guard_*` functions and `dev_guard_*` helpers, and declare purpose,
protected step, and removal or promotion criteria. Permanent semantic tests
belong in the regular suite. Production validation is not disposable.

Before release, review every `dev_guard` occurrence and remove obsolete checks
or promote useful ones. This is a reviewed cleanup, not a bulk deletion rule.

### Step 2c: provenance propagation

Operations and loops retain ordered planned-IR occurrence references. Deferred
element stores carry their own source, not the enclosing parallel loop's source.
Role-loop merging retains each loop's references; SSA and axis renaming preserve
operation references. Removed or folded sites are recorded separately as
transformation sources, without claiming a one-to-one operation correspondence.
The Program also retains transformation sources for removals outside a loop.
These fields are non-comparing evidence: they must not change matching, costs,
capture identity, cache identity or scheduling. JSON exposes source node IDs;
mapping analysis paths to these IDs remains part of Step 4.

The independent design review required the Program-level removal ledger and
non-comparing fields; both are included. Acceptance compares all existing
payload fields after excluding only the newly added provenance fields, and
separately checks stable occurrence IDs against the captured structural tree.
The temporary Step 1 exact-source guards for deliberately evolving contract
classes are retired; permanent provenance tests replace them.

### Step 3a: operation rules and reachable effects

Centralize the existing call families and arithmetic work rules in
`semantics/operations.py`. Validation and pricing are separate: calls embedded
in address expressions still require effect validation even when their
arithmetic is not counted. Validate reachable statements before simplification
can discard effects, including binding values, loop bounds, conditions, store
indices/values/predicates, and every argument of recognized calls. Constant
inactive statement branches and zero-trip bodies are not visited. Expression
selection must preserve its actual eager or conditional semantics.

Classify synchronization, asynchronous commit/wait, fences, register-control
calls and warp collectives separately. Retain effect records with their source,
arguments, execution scope and treatment. A recognized spelling is not proof
that official inference covers its effect. Step 4 must either establish this
coverage or reject an unrepresentable required relation. Unknown calls are
never silently discarded by element-loop flattening.

Block realization binds supported spatial block axes from parent-evaluated
values in lexical scope. A constant false predicate skips the block; a true
predicate executes it. Unknown predicates, unsupported axes, block init and
match-buffer aliases are explicit boundaries until supported with proofs.
Correct absolute reducers by separating absolute-value work from reduction;
do not treat `absmax` as sum. GEMM clear flags must resolve to a boolean or
match the actual innermost temporal loop variable and its first index by object
identity. The latter is a per-operation first-write fact, not a buffer-wide
initialization. Unproved predicates refuse; rerolling cannot relocate a first
write without a separate proof.

The implementation review additionally requires actual call schemas, rather
than TVM registration arities (some registrations do not match constructors).
Copy annotations and all tile-call operands remain definition-time facts.
Effect records retain original and resolved operands, owning loop identities,
conditional-expression arm predicates and participation. Speculative selector
recognition cannot append execution records or fold away collective effects.
Every reached occurrence is recorded once. These records do not by themselves
claim that target inference represents the effect.
Address operands preserve storage identity even when tensor contents are
provided. Pointer-valued lexical bindings currently refuse with
`ADDRESS_BINDING_UNSUPPORTED`: the scalar evaluator must not substitute a
tensor element value into an address expression. Supporting pointer aliases
requires a separately reviewed address-binding contract. A Program-level
call-site ledger retains facts for peeled/drained operations removed by
normalization; Step 4 checks the corresponding transformation obligations.

Independent design review requires tests for hidden effects in all expression
positions, dead statement bodies, block scope and explicit refusal boundaries.
The access/participation work follows in Step 3b. Known overlap, partial-write,
mask and shared-state deficiencies are not accepted as correct merely because
their old implementation returned latency. Any corrected refusal or numerical
change must have per-case semantic evidence before node acceptance.

### Step 3b: access facts and participation (design draft)

Use one `AccessFact` with source storage identity, logical value identity,
read/write mode, normalized region, original index expressions, strides and
element offset, participation, predicate, coverage proof and source references.
Storage identity comes from `buffer.data`, never its printed name. Keep it
separate from value versions introduced by SSA. `ParticipationDomain` retains
temporal loops, logical lanes, physical thread selection and path conditions.
The access contract is used by operation shape/workload reduction and by the
existing reads/writes, offsets, carried-state and SSA consumers; it is not a
report-only side table.

Implement full-tile and existing proven stage/slot projections first. A partial
on-chip access cannot silently become a full buffer. If its value composition
cannot be represented by the official whole-buffer interface, issue a target
capability refusal. Likewise, a partial write must not create a complete new
SSA version. A masked store preserves unwritten values but does not imply an
extra global-memory read. Constant masks can be resolved; unresolved masks need
a proved supported projection or a refusal, not inferred masking from shape.

Repeated identical global access reuses its identity. Independent subregions
and overlapping physical views must remain distinguishable. Missing precision
of cache reuse is different from missing value-flow dependencies; the existing
documented cache approximation is not automatically a semantic rejection.
Mapped operands must carry actual index/shape proof, not just an element count.
No individual thread or CTA graphs are constructed.

Tests cover full/partial copy, partial writes with later complete reads, masked
global stores, explicit tail predicates versus unmasked excess lanes, aliases,
logical/physical participation, correlated derived lanes, and register/shared
carried values. Step 4 is responsible for the final supported event constraints
and effect-coverage gate. Before implementing this draft, independently review
the exact reduction rules and accepted target approximations.

Step 3b1 implementation details approved in the design review:

- Bind accesses at each operation-creation helper. Do not distribute all source
  accesses to all generated operations by a common SourceRef. For absolute
  reduction, abs reads the original source and writes a synthetic tile; reduce
  reads that tile and writes the original destination. A global element update
  similarly separates load, compute and store accesses.
- Record source buffer identity in declarations. Stage projections retain
  physical storage identity but distinct logical values. Generated temporary
  tiles are explicitly synthetic. Scope, dtype, shape, strides and offsets are
  retained with the originating buffer, not reconstructed from display names.
- Full on-chip coverage requires matching starts/extents after only proven
  single-slot and unit-dimension projections. Element writes require an address
  coverage proof: matching lane counts alone is insufficient. A repeated write
  to one element is not a full write, even if its execution count matches size.
- Existing proven thread selections remain valid participation domains. This
  batch does not add a new tail-mask solver. Unproved access predicates refuse;
  already proved complete domains and explicitly supported tail projections
  are not rejected merely because their source syntax was conditional.
- Step 3b2 changes dependency consumers to project on-chip logical values from
  the same accesses. SSA changes the value identity only; RMW reads use the old
  version and writes use the new version. Physical storage and source indices
  remain unchanged. Global identities never enter the old `bufs[name]` lookup.
- Keep current global-view cache approximation explicit. Incompatible aliases
  that affect value dependencies require a separate target-capability refusal.
  This is different from only losing cache reuse precision.

The reviewed address-image proof treats all divisions and remainders of one
original lane as a shared mixed-radix decomposition. It is temporary proof
state, not additional independent execution axes. Non-divisible domains,
non-chain divisors and unproved carries remain unsupported. Original per-axis
bounds are checked before projection. The same image proof serves global and
on-chip accesses: a bounded image whose exact unique cardinality equals the
buffer size covers the full buffer. Reads may repeat those elements; ordinary
writes additionally require their executed write count to equal that unique
cardinality. Reduction uses its separately proved output domain for this
check. A matching element count without the image and bounds proofs is never
sufficient.

### Step 3b2 consumer integration

Step 3b2 consumer implementation is separately reviewed before it starts:

- Read/write projections consume `AccessFact` only. Global accesses remain in
  the contract but never enter on-chip buffer lookups. A non-barrier operation
  requiring operands cannot silently fall back to the old operation-kind table
  when its access facts are missing.
- Storage identity establishes physical aliasing; logical values establish
  versions. SSA resolves all reads against the incoming state before assigning
  new write versions. It changes the logical value, not the original address,
  storage identity, participation or provenance. Compatibility fields used by
  the target emitter must match these projections.
- Explicit elementwise old-value/new-value operands can be represented
  separately. An implicit accumulating GEMM or reduction cannot be emitted
  with a new uninitialized output in place of the required old value. Until
  Step 4 proves a target representation, such a conflict receives
  `TARGET_STATE_VERSION_UNSUPPORTED`; inserting a copy is not itself proof.
- Read-before-write state relations are storage-neutral. Record ordinary
  shared-state recurrence separately from staged-slot reuse, with loop scope,
  readers, writers and storage identity. Do not set a register-only target
  carried flag on shared storage. Unsupported ordinary shared recurrence
  receives an explicit target refusal.
- Partial on-chip reads remain at the reviewed Step 3b1 boundary. This consumer
  migration does not restore the previous count-only mapped-operand annotation.
  Tests cover absent facts, global projections, distinct SSA reads/writes,
  implicit RMW conflicts, aliases, shared/register recurrence and ring reuse.

### Step 4 integration boundary

Step 4 consumes the reviewed access and operation contracts. It does not add
another TIR traversal or reconstruct a second scheduler. The implementation is
split into two review gates:

1. Normalize copy mechanisms and typed relations, then reduce the semantic
   result to the official Program. Preserve the actual mapping from adapter
   operations to emitted official operation paths, including inserted casts.
2. Account for effect coverage, integrate the same result into model, joint and
   report paths, and complete the module extraction. A recorded effect is not
   automatically a modeled synchronization constraint.

An effect coverage record identifies the source occurrence, required relations
and affected storage, the checked facts and rule, and the official operation or
relation references. Its treatment is one of:

- `represented_by_official_inference`;
- `represented_by_explicit_relation`;
- `absorbed_by_verified_transformation`;
- `outside_timing_model`;
- `unsupported`.

The fourth category explicitly discloses an analysis limitation; it must not
claim an unmodeled synchronization is covered. Required completion or visibility
relations that cannot be proved or expressed receive a capability refusal.
Register-control evidence, for example, does not prove the final register
allocation and must not be presented as an exact occupancy measurement.

Official ordinary-buffer flow, carried values and buffer-slot lifetimes can
cover source synchronization only when their storage, slot, generation,
participant and reader sets match. An actor's issue order is not completion
order. A zero-cost Sync node is not by itself a proof of barrier semantics.
Named-barrier relations retain participant counts and source versus completion
events. WGMMA wait counts require a checked association with submitted groups;
`wait(1)` cannot be interpreted as either wait-all or an arbitrary single GEMM.
Peeled or drained operations require a transformation witness before their
effects may be marked absorbed. A union of source IDs is not that witness.

The existing `loop.schedule.after()` interface expresses completion-to-start
relations. Other endpoints must use the official public dependency contract, if
supported, or refuse explicitly. Supplementation must never be used to hide an
incorrect automatically inferred edge. Kernel-wide copy-family evidence may be
retained as a labeled mechanism assumption, not as proof of an individual
copy's barrier protocol. The emitter consumes this choice instead of making it.

Record IDs from actual Builder return values and resolve their paths through
the official Program's operation sites. Where a copy requires a representation
conversion, emit the move and register conversion explicitly through public
Builder calls so that both returned operations can be attributed. Do not infer
this correspondence by zipping operation lists or parsing generated name
suffixes. Officially generated release operations are attributed to their
buffer lifetime and incoming reader relations, not mislabeled as source
barrier occurrences. Additional dependencies are applied to immutable public
Program contracts, never by mutating Builder private state.

The Step 4a design review makes these API boundaries explicit:

- The pinned public dependency contract supports only a target `start` event.
  A target `done` relation needs a separately proved representation or refusal.
  Both endpoints must belong to the same Pipeline. Scope matching uses the
  operation site's structural chain, including prologue/body/epilogue.
- Source maps use `(launch, op_id)` from actual emitted objects. Every explicit
  adapter product must be mapped; an omitted cast cannot be hidden under a
  generic generated-operation label.
- Builder-generated buffer-release attribution is captured before adapter
  gates are injected. A new gate must not be mistaken for an original reader.
  A single-reader release is that reader's completion; a multi-reader release
  can be a derived Sync. These are not interchangeable start events.
- Mapped operands export their proved indices, execution domain and, where
  applicable, producer-to-value projection. An element count alone is not an
  address map. TileSight records this descriptor; validation remains the
  adapter's responsibility and does not imply arbitrary gather support.
- Reusing an immutable emitted Program with only `Launch.residency` replaced
  is permitted only after comparing it with rebuilding at residency one and
  greater than one. Model and joint analysis must keep the same structure.
- Official analysis does not propagate input operation metadata to all output
  operations. Report provenance therefore uses an adapter sidecar. Perfetto
  paths differ from Program paths: resolve actual service/completion intervals
  through their operation ID, launch and group, then annotate event arguments.
  Never infer correspondence from suffixes or change event times and tracks.

Implementation tests must inspect the emitted contracts and include wrong
slots, generations, participant counts, missing readers and distinct wait
counts. The real examples are integration tests, not name-based exceptions.
Step 4's detailed synchronization rules require an independent design review
against the actual planned IR before implementation.

The isolated Step 4a preparation passed 21 focused tests, including explicit
conversion in both shared/register directions, nonzero iteration windows,
actor order, immutable residency replacement and synthetic joint feedback.
Independent draft review also checked every path-bearing trace event in the
four primary examples. This is preparation, not the integration gate: the
draft predates Step 3b2 and must be merged without replacing its access/state
contracts, then reviewed and tested against the accepted Step 3b2 baseline.
Synthetic feedback verifies plumbing only; it is not an NCU measurement.

The preliminary read-only audit of the frozen Step 3a examples found 8 effect
occurrences in explicit WS GEMM, 3 in compiler WS GEMM, 43 in GQA, and none in
GELU or Sum at the selected planned-IR layer. Absence at this layer is not a
claim that device IR contains no synchronization. The pinned TileLang WGMMA
macro submits one group after its tile atom nest and only waits internally when
`wg_wait >= 0`; this provides a versioned call-semantics rule rather than an
operator-name heuristic. Named-barrier counts must include both an arrive
participant set and the sync participant set. Compiler-generated TMA
`emit_arrive` may contribute one elected-leader arrival rather than one arrival
per producer thread.

For GQA, the audit identified four missing wait-to-successor constraints in the
canonical loop: QK completion gates the following max-state copy at distance
zero, and the preceding PV completion gates the following logsum update at
distance one, for each consumer. A read-only experiment adding these constraints
retains 447.05435769780584 us. Unchanged latency does not establish that the old
graph contained the constraints. Source event ordering and transformation
witnesses, not operation names, must determine these endpoints and distances.

The audit also found that the existing reroll matches only GEMM signatures;
GQA's first softmax work differs from its steady-state work. A possible boundary
cost approximation must be reviewed separately from synchronization coverage.
It must retain actual first/last work and state initialization, identify every
substituted cost, and never treat missing initialization, altered groups or
unproved dependencies as a cost-only difference. The conditional policy below
has passed pre-review, but its application to the current GQA transformation
has not yet passed implementation review. The strict alternatives are to retain actual boundary
operations with an explicitly supported composition, or refuse an unsupported
projection; an informal note alone cannot establish transformation correctness.

The pre-review permits a distinct `BoundaryCostApproximation` policy without
requiring tensor-value equivalence. Its gate concerns information needed for
performance analysis: altered arithmetic values must not determine addresses,
extents, participating domains, synchronization or operation selection. Actual
first/last definitions, accesses, initialization and required relations remain
available and must have coverage in the emitted Program. Extra template work
or scheduling constraints are labeled model assumptions, not source accesses
or exact RAW edges. Replacement work does not necessarily give an upper bound.
This conditional policy approval is not approval of the current GQA folding.

Preserve an ordered semantic event stream during the existing interpretation,
with source scope, participation and operation/effect occurrence references.
Do not sort printed node IDs to reconstruct execution order. Wait-group
analysis uses a finite queue summary in each proved participant domain; it
does not enumerate every iteration. Frontier resolution follows the existing
sequence/branch/loop structure and refuses unproved alternatives. Transformation
witnesses map source occurrences and iteration domains to canonical operation
occurrences and boundary instances. Raw boundary facts survive normalization,
but remain evidence in the same analysis chain rather than a callable second
parser. Only the pinned, checked call-group protocol is initially supported.

The Step 4b input review requires definition-time participation and owning-loop
facts on tile calls, not only on effect calls. An event has its own occurrence
ID: multiple effects in one statement are not deduplicated by `SourceRef`.
Order applies within a proved control scope and participation domain; it does
not impose a global order across branches or actors. Barrier declarations retain
physical storage identity, source scope, original and resolved slot/count facts.
These facts are collected by the existing visitor. Unknown declarations remain
unproved. Folded boundary operations retain their complete accesses, work and
initialization, with mappings produced by the transformation itself. The
protocol validator consumes these facts rather than parsing TIR a second time.

The finite-protocol design passed independent review with these implementation
conditions. Arrival counts must be proved from disjoint participant domains or
an explicit compiler leader rule. Slot and phase expressions must establish
the initial generation and subsequent reuse. WGMMA group summaries must retain
the submitted order and remaining-group count; an arrival between a wait and
the next modeled operation cannot be skipped without proving its release is
subject to the same completion requirement. Source iteration domains and signed
canonical dependency distances are recorded separately.

Release constraints refer to actual public `buffer_slots` release events. All
existing reader-completion dependencies remain intact. A release that is a
computation's completion event cannot be replaced by that computation's start.
The eight-edge GQA prototype uses only public Program dependencies and predicts
448.343187 us, compared with 447.054358 us before supplementation. These are
research results, not the current implementation or an accuracy claim.

The official finite expansion retains a dependency only when both endpoint
iterations exist. Its default macro boundary estimate still needs a separate
`BoundarySchedulingApproximation` disclosure. Neither a steady-state witness
nor a finite expansion of the canonical template is described as the actual
source prologue and epilogue. The pure protocol tests and read-only real-case
fact checks approve the design boundary only; implementation acceptance still
requires the single-visitor collector, source variants and independent review.

### Final acceptance freeze

After the final development review, preserve an immutable source snapshot and
record its digest, adapter base commit and dirty patch, compiler version,
TileSight revision, TileOPs revision, case catalog and hash seed. Run the full
test suite, representative model/report checks and the fixed 273-case scan
against that snapshot. Compare status, refusal stage, normalized structure,
workload, traffic, dependencies, execution environment and latency separately.
New metadata is compared under its own invariants rather than ignored without
an explicit field list.

Reusing runtime observations still requires their original identity checks.
Historical observations from another compiler remain mismatches or skips.
Synthetic observations may test joint-interface plumbing, but must be labeled
as synthetic and are not runtime validation. No fresh NCU capture is required
by this refactor's acceptance scope.

The acceptance result distinguishes implementation completion from functional
coverage. It reports successful cases, supported refusals, construction errors,
regressions and unresolved findings separately; the count of successful cases
is not an operator count. Final acceptance and its independent review are
read-only. Any newly found implementation defect is recorded for subsequent
development, without editing code, tests or case inputs during acceptance.

## Completion status

- Design re-review approved Step 0/1 after the relation contract and inference
  responsibilities were clarified.
- Step 0 baseline tests: 32 passed and 2 skipped on TileLang 0.1.12. The fixed
  catalog baseline remains 148 complete, 119 refused, and 6 build failures.
- Step 1 moves the seven existing neutral contract classes into
  `semantics/contracts.py`, retaining import aliases in `translate.py`.
  `api.py` and `emit.py` now import the central definitions directly. No class
  fields or analysis rules change. Temporary source-parity guards and permanent
  basic contract tests were added.
- Step 1 tests: 37 passed and 2 skipped in 24.48 seconds on the same remote
  environment; 17 passed and 22 dependency-related skips on Windows. The remote
  baseline took 24.29 seconds; these suite times are not a parser benchmark.
- Independent implementation review passed: all seven moved class definitions
  are identical to the baseline, and compatibility imports reference the same
  objects. Import-path checks must select this checkout's `src`, not an
  independently installed distribution.
- The two remote skips are joint-adoption tests whose recorded observation uses
  another TileLang version. They do not constitute successful joint validation.
- Step 1 catalog comparison completed: all 273 case identities, statuses,
  refusal categories and residency values match. Of the 148 complete cases,
  147 latencies match exactly. Adaptive average pooling changed from
  0.5280804477064078 to 0.5280775303936007 microseconds (approximately 0.00055%).
  The user accepted this numerical difference as non-blocking; its cause has
  not been established. Step 1 is accepted.
- Step 2a adds `SourceRef` and `StatementNode`, a structure extractor and the
  shared `ExpressionContext`. The main statement recursion and elementwise
  flattening now consume tree children. Independent code review passed; it
  confirmed that the expression evaluator is unchanged apart from its name.
  Remote tests passed with 45 passed and 2 observation-version skips in 24.25
  seconds. Windows tests passed with 22 passed and 25 dependency-related skips.
- Step 2a retains existing interpretation in helper recognizers, block init and
  block predicates. Branch state merging, nested thread-domain intersection,
  loop exits and propagation of source references to output operations remain
  pending. This batch does not claim new kernel coverage or completed context
  semantics. Full-catalog comparison completed: all 273 case identities,
  statuses, refusal categories and residency values match Step 1; all 148
  successful latency values match Step 1 exactly. Step 2a is accepted.
- Steps 1 and 2a were committed as `b0c72ed`; no remote push was performed.
- Step 2b1 centralizes contiguous physical thread domains. Nested then/else
  domains intersect or subtract from the parent domain, empty arms are skipped,
  and existing discrete thread selections intersect the actor's domain. A
  disconnected complement remains unsupported. Independent code review passed,
  including 9,900 interval checks against integer-set semantics. All 11 new
  thread-domain tests passed on TileLang 0.1.12. The full remote suite passed
  with 56 passed and the same 2 observation-version skips in 24.92 seconds.
  Catalog comparison completed: all 273 identities, statuses, refusal categories
  and residency values match Step 2a. All but the previously accepted pooling
  fluctuation have identical latency values. Step 2b1 is accepted.
- Step 2b1 does not change role classification (`ws`), merge branch variable
  state, or resolve loop exits. Those changes and Steps 3 through 5 remain
  pending. No existing numerical expectations have been changed.
- Step 2b2 isolates branch contexts, replays analyzer ranges on forks, scopes
  lexical bindings, and preserves a separate context snapshot for each deferred
  elementwise store. Private scalar state is limited to single-element
  `local.var` storage. Missing else paths retain entry state; unreachable paths
  are excluded. Unsupported writes become unknown rather than restoring stale
  constants. General loop-exit summaries remain Step 2b3.
- Initial independent review rejected Step 2b2 because an uninitialized scalar
  read could resolve to a later write. Definition-time capture now represents
  such reads as immutable unknown values with reasons. These values fail when
  needed, while ordinary runtime data retains its access expression. Scalar
  reads and writes validate indices and predicates, including the existing
  counter recognizer. Independent re-review passed, including a separate remote
  run of all 24 branch-context tests. Catalog comparison is complete.
- Step 2b2 remote tests currently pass with 80 passed and the same 2
  observation-version skips in 24.15 seconds. This includes 24 permanent
  branch-context tests; passing tests do not replace independent review or
  whole-catalog acceptance.
- Step 2b2 catalog comparison: all 273 case identities, statuses, stages and
  residency values match Step 2b1 (148 complete, 119 refused, 6 build failures).
  All 148 successful final latency values match exactly. Successful Program,
  traffic, launch, loop and residency payloads also match. The existing failing
  `adaptive_max_pool2d_with_indices_kernel-explicit-f16` now refuses earlier:
  `SCALAR_STATE_UNRESOLVED` for the loop-carried `best` update replaces
  `INDEX_UNSUPPORTED`. Its partial Program/launch payload is correspondingly
  less complete because rejection occurs earlier. This is not additional
  coverage, and failed-case partial payloads are not claimed to be identical.
- Two operation-level timing differences were investigated separately:
  `inf-norm-f16-8192x8192` and `cumprod-row-f16-8192x8192`. With identical
  `PYTHONHASHSEED=0`, old and new Program and operation payloads match exactly
  for both cases. Cumprod with seeds 0 and 1 reproduces the two observed timing
  values in both implementations. This establishes run-seed sensitivity rather
  than a regression from this batch; the underlying cause is not yet localized.
  These small timing differences also propagate to single-CTA estimates and
  their upper bounds, but final kernel latency is unchanged. Future controlled
  comparisons should record and fix the hash seed. Independent result review
  confirmed these comparisons and accepted Step 2b2.
- Step 2b2 detailed results are retained outside the repository documentation
  under the remote run directory
  `/home/ang.gao/tilesight-structured-step2b2-jt6uJg/`. The checkout is
  `b0c72ed` plus the reviewed 2b1/2b2 working-tree changes, not a new commit.
  Loop-exit summaries, role classification, general access contracts and source
  reference propagation are still pending; this batch does not finish Step 2.
- The Step 2b3 design passed independent re-review after adding selector
  invariance, explicit refusal of unsupported parallel control state, address
  escape checks and one-trip interpretation. This approves the implementation
  boundary, not the implementation or its acceptance tests.
- Step 2b3 implementation review identified recurrence type changes, signed
  delta overflow, storage declarations mistaken for allocations, and an address
  alias combined with a discarded nested call. The fixes have dedicated tests
  and passed independent re-review, including an independent run of all 60
  loop/branch tests. The full remote suite passes with 116 passed and the same
  2 observation-version skips in 24.04 seconds. Windows tests pass with 29
  passed and 89 dependency-related skips; they do not replace compiler-backed
  validation.
- Step 2b3 catalog comparison completed with `PYTHONHASHSEED=0`: all 273
  catalog input identities, statuses, stages and residency values match Step 2b2. There are
  still 148 complete cases, 119 refusals and 6 build failures. All 148 final
  latency values match exactly, as do Program, traffic, launch, loop and
  residency payloads. Nine existing failures now refuse earlier: six on
  unsupported parallel scalar state, and three on the address-escape check. Their
  partial payloads remain unchanged. These are not additional successful cases
  or evidence of new kernel defects.
- Five operation-level timing differences in Cumsum, MeanPooling, Remainder,
  Var and VarMean disappear when the frozen Step 2b2 code is rerun with the
  same hash seed. Program, traffic, launch, loops, residency, operations and
  estimates then match exactly for all five. The original Step 2b2 catalog run
  did not fix the seed. No cost or expected numerical result was changed.
  Raw results are retained at
  `/home/ang.gao/tilesight-structured-step2b3-JciqUu/coverage`, with controlled
  old-code reruns in `parity-old-seed0/` under the same parent. The generated
  repository coverage table has been refreshed. Independent result review
  confirmed numerical parity but found that the three address-escape refusals
  are false positives: the barrier's integer phase argument is passed by value.
  The correction has its own review gate above. This node is not yet accepted.
- Generated-source identity is a separate unresolved comparison issue. Four
  full-scan reports differ only in `identity.kernel_source_sha256`: Std,
  `gdn-bwd-parallel-tl-s8192`, `gdn-prefill-h-recurrence-bthd-tl-s8192`, and
  `attention-bwd-f16-s8192-h16-kv16`. A controlled VarMean rerun also produced
  a different generated-source hash despite identical input TIR, planned IR
  and model payloads. Repeating capture on the unchanged Step 2b2 code produced
  the new scan's hash, so the hash variation is reproducible without this
  refactor. The exact generated-text difference has not been established;
  original generated CUDA text was not retained in these scan reports. This
  node does not change identity rules or claim runtime observation identity
  equivalence for those hashes.
- The address-argument correction passed independent design and implementation
  review. `address_of` now identifies only its target buffer; loads in its
  indices and integer phase arguments do not establish address-taking. The
  independent reviewer reran all 42 loop tests successfully. Full remote tests
  pass with 122 passed and the same 2 observation-version skips in 23.94 seconds.
  A separate fixed-seed catalog scan completed at
  `/data2/users/ang.gao/tilesight-step2b3-address-O5pbmD/coverage`. Its first
  attempt at `/home/ang.gao/tilesight-structured-step2b3-address-69wh60/coverage`
  was interrupted by a full root filesystem; that partial run is retained and
  is not an acceptance result. The rerun uses the same reviewed code and
  dependencies, with output and temporary files on the user's writable data
  volume. The original completed scan and its implementation remain frozen.
  No test
  expectations, kernel configurations or runtime identity rules were relaxed.
- Independent result review accepted Step 2b3 after the correction. All 273
  catalog input identities, statuses, stages, residency values and final latency
  values match Step 2b2. All 267 available paired reports have identical Program,
  traffic, launch, loop and residency payloads. The same five operation-timing
  differences disappear in the controlled seed-zero comparison. The three false
  escape refusals are gone; those cases again reach their original unsupported
  branch conditions. Six existing refusals now stop at the agreed parallel-state
  boundary. Coverage remains 148 complete, 119 refused and 6 construction failures.
- In the corrected scan, six refused reports differ only in generated CUDA
  source hash: `attention-bwd-f16-s8192-h16-kv16`, `deltanet-bwd-parallel-s8192`,
  `gdn-bwd-parallel-tl-s8192`, `gdn-dh-recurrence-bwd-tl-s8192`,
  `gdn-prefill-h-recurrence-bthd-tl-s8192`, and `group_conv2d_kernel-explicit-f16`.
  Their planned IR and other identity fields match. These are distinct from the
  six construction failures and remain a separate identity-stability finding.
  The generated coverage table now reflects the corrected scan. No commit or
  push has been made for Steps 2b1 through 2b3. Source propagation, general access
  contracts and later integration gates remain unfinished; this is not final
  acceptance of the entire refactor.
- Step 2c code review passed. Remote tests passed with 134 passed and the two
  existing observation-version skips (24.42 seconds); Windows tests passed with
  34 passed and 102 dependency skips. The independent reviewer also ran all 12
  provenance tests, including the five real examples. The fixed-seed catalog
  scan at `/data2/users/ang.gao/tilesight-step2c-53L5Or/coverage` retains all
  273 statuses, refusal codes, input identities, residency and final latencies.
  All 267 paired reports retain Program, traffic, launch, loops, residency,
  operations and estimates when only the newly added provenance fields are
  excluded. Seven reports have different generated CUDA hashes: Std and
  VarMean (complete), and DSA basic decode, DeltaNet backward parallel, GDN
  backward parallel, GDN backward recurrence and GDN grouped replay (refused).
  Planned IR and all other identity fields match. This is recorded separately;
  runtime identity checks remain unchanged. The comparison receipt is
  `comparison.json` beside the scan. Independent result review accepted Step 2c.
- Step 3a implementation passed independent re-review after repairing call
  schemas, conditional-effect domains, speculative duplicate recording,
  address/value capture, folded-call retention and safe discovery of malformed
  regions. The final implementation snapshot is
  `/data2/users/ang.gao/tilesight-step3a-r5-eNbzer/adapter`.
  Full remote tests pass with 180 passed and the same two historical
  observation-version skips in 24.77 seconds. An old loop-alias test now asserts
  the earlier pointer-binding rejection; it does not bypass the check.
  The final 273-case scan and independent result review are complete. Step 3a
  is accepted and Step 3b may proceed.
- Intermediate Step 3a scans retained 148 complete cases, 119 refusals and six
  construction failures. FP8 quantization changes from 0.03800165533301689 us to
  0.040736895265593445 us because the previously omitted absolute-value operation
  before maximum reduction is now modeled. The other 147 successful final
  latencies match Step 2c. Eleven existing unknown-call failures are rejected
  earlier with `CALL_EFFECT_UNSUPPORTED`. These intermediate receipts do not
  replace the final-version scan or its independent acceptance review.
- The final Step 3a scan has the same 148 complete cases, 119 refusals and six
  construction failures. The FP8 absolute-value correction is the only changed
  successful final latency; the other 147 match exactly. Eleven previously
  refused cases now stop at the earlier call-effect boundary. Five reports
  differ only in generated CUDA hash: Std and VarMean (complete), attention
  backward, GDN backward recurrence and GDN grouped replay (refused). Planned
  IR and other identity fields match. Four construction-error text differences
  are temporary paths or truncation of the same compiler/GPU errors. No
  observation identity check was relaxed.
- Independent Step 3a result review checked all 267 paired reports, including
  fields outside the comparison script's selected payloads. It also rebuilt
  all five examples and validated effect, call-site and initialization source
  references against each captured statement tree. The catalog has 152
  nonempty partial or complete Programs with 520 call sites and 75 effects;
  these counts include refused profiles and are not additional successful
  analyses. The final receipt is `comparison.json` beside the r5 scan.
- Step 3b1's first implementation snapshot passed 194 tests with the two
  historical observation-version skips, but independent implementation review
  did not pass. It found global-index flattening that could hide per-axis
  out-of-bounds accesses, incorrect Cartesian footprints for correlated lanes,
  same-storage view deduplication before layout validation, and array accesses
  incorrectly accepted by the private-scalar lane rule. The implementation
  remains under development; those passing tests are not an acceptance gate.
- Early Step 3b1 scan results also expose existing unmodeled partial register
  reads in the row product case and guarded global loads in logical edge
  reductions. These are adapter access/target-contract limitations, not kernel
  defects. They must not be silently treated as full-buffer reads or masked
  accesses merely because the declared tensor is smaller than the lane domain.
- The r3 diagnostic scan completes with 130 successful cases, 137 refusals and
  six construction failures. The 18 losses require individual access evidence;
  this is not an accepted coverage baseline. Among cases still successful,
  five now keep distinct temporary values for different reads from the same
  source storage. Their old implementation incorrectly merged those operands.
  Successful final latencies are unchanged in this intermediate scan.
- Step 3b1 r5 passes 203 tests with the two historical observation-version
  skips (26.22 seconds), but independent review still rejects it. A private
  scalar cached for an eight-lane operation was incorrectly reused in a later
  four-lane operation. The review also requires preservation of proved access
  predicates, conjunction of first-write exclusions with existing predicates,
  and equivalence of implicit and explicit dense strides. These are development
  findings; the final acceptance freeze has not occurred.
- Step 3b1 r8 passed independent implementation and result review. The frozen
  snapshot is `/data2/users/ang.gao/tilesight-step3b1-r8-YiwJLW/adapter`.
  Remote tests pass with 211 passed and the same two historical observation
  skips in 25.43 seconds. The fixed 273-case scan takes approximately seven
  minutes and seven seconds and returns 131 complete, 136 refused and six
  construction failures. All 131 common successful final latencies are exactly
  unchanged. Five Programs now distinguish temporary operands with different
  source index mappings; corresponding notes and unchecked-register lists
  change, but numerical residency, traffic and operation costs do not.
- The 17 newly refused cases have independently reviewed source-index and
  old-target evidence: five require conditional access domains, and twelve
  require selected, partial or composite on-chip values. They are current
  projection limitations, not kernel defects. In particular, Mamba-CB's two
  branches jointly write its output; the missing capability is faithful
  conditional-domain consumption, not a claim that its false branch is unwritten.
  Sinusoidal's complete broadcast footprint is supported and was restored.
- The r8 review compares all 273 rows and 267 paired reports, not just status
  totals. Thirty-two pre-existing refusals now stop at the earlier access
  boundary. Five refused reports change only their generated CUDA hash; planned
  IR and other identity fields match. The six construction failures retain
  their categories. The 2,086 access records retain source, storage and proof
  facts. Detailed receipts, including the 17-case evidence, remain beside the
  external scan. This accepts Step 3b1, not the entire refactor or full-catalog
  support; Step 3b2 starts only after this review.
- Step 3b2 r4 passed independent implementation and final result review.
  The frozen snapshot is `/data2/users/ang.gao/tilesight-step3b2-r4-2MplHt`.
  Tests: 258 passed, two historical observation-version skips, 25.06 seconds.
  All 273 cases finished: 127 complete, 140 refused, six unchanged construction
  failures. All 127 common successful final latencies match exactly.
  Four formerly successful cases now refuse implicit accumulation with different
  input and output value versions. Source statements and old access/output
  conflicts were independently checked; these are adapter representation
  limitations, not invalid kernels. No configurations were changed.
- The 3b2 review covers all 267 paired reports. Four single-trip reductions no
  longer declare a false distance-one register carry. New access metadata
  accounts separately for 92 source projections, 42 executed-element counts,
  24 participation records and six SSA value updates. Two old refusals move
  to earlier, more specific state boundaries. All other numerical fields match.
  Engram and four refused cases show generated-source hash changes with identical
  planned IR. Repeated Engram lowering with the same code reproduces both exact
  hashes; reduction-workspace aliases change while referring to the same address.
  Runtime identity checks remain strict. The other four hash changes are retained
  as separate unresolved identity-stability observations. Detailed evidence is in
  `final-receipt.md` and `engram-identity-evidence.md` beside the frozen scan.
- Step 4a passed independent implementation and full-field result review.
  Snapshot: `/data2/users/ang.gao/tilesight-step4a-integrated-r3-oNSWGM`.
  The same code passes 280 tests with two historical skips in 28.26 seconds;
  the reviewer independently reran all 22 emission tests. The full catalog
  remains 127 complete, 140 refused and six construction failures. Every prior
  report field matches except separately recorded generated-source hashes.
  The new emission sidecar and 814 operation source records were checked against
  actual public Builder products, including six representation conversions and
  two explicitly derived buffer-release nodes. All 127 CSV tables preserve old
  values and expose matching source columns. Model and synthetic joint plumbing
  reuse one Program; this test is not a new NCU measurement.
- The Step 4a scan's five tool-file byte hashes differ from the previous scan
  because the isolated Windows archive retains CRLF; normalized source text is
  exactly identical. Original identities are preserved, not rewritten. Five
  generated CUDA hashes also differ with identical planned IR. Engram is one
  previously reproduced variant; the others remain separately recorded identity
  observations. An earlier archive-only scan lacked Git metadata and failed
  the tool's identity preflight; it was stopped and is not an acceptance result.
- Step 4b1's integrated collector passed independent code and result review.
  Snapshot: `/data2/users/ang.gao/tilesight-step4b1-integrated-r1-d97Z6k`.
  Full tests: 296 passed, two historical skips, 30.02 seconds; the reviewer
  independently reran the 16 source-event tests. All 273 statuses and successful
  latencies match Step 4a (127 complete, 140 refused, six construction failures).
  All 267 report payloads match except five separately retained generated-source
  hashes. Planned TIR and 522 CSV files are unchanged. These checks accept fact
  capture only: ordered source events, barrier declarations, definition-time
  domains, direct source-product bindings and immutable reroll snapshots are not
  yet claims that every synchronization constraint has been represented.
- Step 4b2 r1 is an isolated development candidate, not an accepted integration.
  Its five representative kernels and 15 targeted tests run, but independent
  review found concrete counterexamples. The finite protocol proof must connect
  the actual shared-memory write/read slot to ready/free barrier generations;
  matching barrier counts and capacity alone is insufficient. WGMMA participation
  must satisfy its complete warpgroup requirement, independently of whether a
  modified barrier count is self-consistent. An embedded wait must discharge all
  preceding completion obligations, not erase pending groups. Unsupported wait
  arrangements may be refused rather than extending to a general solver.
  Definition-time physical thread identity is retained when needed to prove
  guards, never reconstructed from a variable's printed name. Each counterexample
  becomes a targeted regression test before this node can pass re-review.
- Step 4b2 r2 closes the four initial counterexamples, including the source
  boundary RAW-order mismatch, but does not pass review. A fifth real-TIR
  variant removes the accumulator carry by clearing every iteration. This
  exposes a missing completion-to-next-iteration edge after a trailing
  `wait0`. Completion of the entire Loop is not a witness for a wait at every
  iteration boundary. The finite fix must verify an existing exact carry or
  dependency, or emit the corresponding typed relation; it must not depend on
  incidental accumulator state.
- Step 4b2 r3 passes independent code review and 25 targeted protocol tests.
  Its complete suite has 321 passing tests and two historical skips (52.21
  seconds). This is not yet the result gate. The preceding r2 scan exposes two
  new refusals at multi-product source events, which require inspection before
  acceptance. A source operation may legitimately produce several public
  operations, as already supported by Step 4a's attribution contract; merely
  counting those products is not a sufficient reason to reject their source.
- Step 4b2 r4 passes independent code review and 30 targeted protocol tests.
  Its complete suite has 326 passing tests and two historical skips (70.76
  seconds). The two over-conservative refusals are removed by a narrow group
  frontier contract: retain every real source product and Builder site, prove
  their existing issue order, and connect pending completion to the first
  start. The last issue is not treated as aggregate completion. Asynchronous
  GEMM groups retain their single-product requirement. Both affected catalog
  cases recover their exact preceding estimates. The same frozen r4 catalog
  scan and independent result gate remain pending.
- Step 4b2 r4 does not pass the result gate. The catalog remains 127 complete,
  140 refused and six failed, but BMM's estimate rises from 3492.698 to
  5880.044 microseconds. The source contains a compiler plan with stages
  `[0, 0, 2]` and order `[0, 1, 2]`; `InjectSoftwarePipeline` runs after the
  captured snapshot. Actual lowering issues the next prefetch several logical
  iterations ahead. A syntax-based distance-one completion-to-copy edge is
  therefore false. The same issue changes basic GEMM's internal II even where
  its final estimate is unchanged. This is an adapter defect, not a cost-model
  difference. Preserve real plan annotations and source-child bindings, then
  prove the logical-to-physical iteration mapping before adding such an edge.
  Stage count alone is not a proof. The next frozen revision requires both
  targeted schedule tests and another full result gate.
- Step 4b2 r5 records the actual compiler plan and maps physical epochs to
  logical iterations. Its suite has 340 passing tests and two historical
  skips (91.32 seconds), and BMM recovers the preceding estimate. Independent
  review nevertheless finds an unsupported startup gap when synchronous GEMMs
  occupy different stages in a short loop. A target absent from the next
  physical epoch is not necessarily exhausted; it may not have started yet.
  The approved refinement admits only copies at stage zero and synchronous
  GEMMs at one common maximum stage, with complete source bindings and order
  evidence. Other plans receive a capability refusal. This is a deliberate
  finite proof boundary, not a new general scheduling algorithm.
- Step 4b2 r6 passes cumulative independent code and full-field result review.
  The frozen source is `/data2/users/ang.gao/tilesight-step4b2-r6-6jlV62/adapter`.
  Tests: 343 passed, two historical observation-version skips, 89.82 seconds;
  the reviewer independently ran 47 protocol tests and checked 8,640 finite
  occurrence combinations. All 273 statuses, refusal codes, inputs and residency
  records match the preceding 127 complete / 140 refused / six failed checkpoint.
  All 267 `kernel.tir.txt` files and report `planned_ir_sha256` values match.
  Of 127 successful latencies, 126 are identical;
  catalog GQA changes from 643.2124976974134 to 643.3078033733558 microseconds
  (+0.014817%). Its selected II is unchanged; the change is at the loop boundary.
  BMM receives two distance-three edges with no II or final-time change. Basic
  GEMM receives two distance-two edges: recurrence II changes, but selected II
  and final time do not. Ten generated-CUDA hashes differ and remain separate
  observations; identity checks are not relaxed. No new NCU measurement is made.
- The final mechanical extraction passes independent review and 343 tests with
  two historical skips in 93.14 seconds. Its 28 interpretation definitions,
  49 protocol definitions and normalization body retain AST identity. Four
  public protocol contract types move to `contracts.py`; compatibility aliases
  reference the same definitions. All 50 source/test hashes in the main working
  tree exactly match the independently tested snapshot at
  `/data2/users/ang.gao/tilesight-module-r6-review-YMsqxv/adapter`.
- A presentation-only closure follows the r6 gate: compiler-pipeline plan
  witnesses and limitations already exist in JSON, but must also be visible in
  HTML and CSV. Render the same seven fields without interpreting them or changing
  Program, timing or protocol rules; test round-trip values, escaping and empty
  results. Review this closure independently before freezing Step 5. Final
  acceptance remains strictly read-only.
- Presentation closure passes independent review. Only `report.py` and the new
  `test_report_schedules.py` differ from the accepted mechanical snapshot. All
  seven witness fields round-trip through CSV and escaped HTML in both synthetic
  tests and the real frozen BMM/basic-GEMM reports; source JSON remains unchanged.
  Full tests: 349 passed, two historical skips, 88.82 seconds. All 51 source/test
  hashes in the main tree match the tested copy. The implementation is now frozen
  for final read-only acceptance at
  `/data2/users/ang.gao/tilesight-final-acceptance-W3Hl2C9D/adapter`.
- Final read-only execution completed against that snapshot: 349 passed and
  two historical skips in 90.53 seconds; all five example bundles complete;
  catalog check passes; 273 cases finish in 453.13 seconds with 127 complete,
  140 refused and six existing construction failures. Every successful latency
  is exactly equal to accepted r6. All 267 paired reports match except eight
  generated-CUDA hashes on already refused cases; the original values remain
  available. All 524 prior CSV files match, with two new compiler-plan evidence
  tables. Four existing failure texts have only path/truncation differences.
  No finding was repaired during this gate.
- The final source archive and all 402 snapshot files remained unchanged.
  Separate same-environment parser observations preserve input planned-IR
  digests and normalized structure. GEMM at 128/256/512 iterations retains six
  operations and one loop, with warm parser medians around 25.5 milliseconds.
  This does not establish statistical speedup, internal-memory complexity, or
  backend/protocol performance. The final validation summary distinguishes
  this evidence from whole-suite wall time and historical GPU measurements.
- The final coverage is not the initial 148-case success set: 21 additional
  refusals are the independently reviewed access/state projection limitations.
  Matched real-observation joint revalidation and generated-source hash
  stability remain open. Synthetic feedback tests do not close either item.
  Final acceptance is scoped to the reviewed implementation and documented
  boundaries, not full catalog support or new measured accuracy.
- Final independent review accepts the scoped implementation and regression
  evidence with those limitations explicitly retained. It independently checks
  the archive/scripts/source identities, all 273 unique case IDs and summary
  counts, all paired JSON fields, existing/new CSV tables, report evidence,
  representative Perfetto attribution and the parser timing receipts. The
  source/test files in the working tree remain identical to the tested snapshot;
  only documentation and the result table are updated after validation.
