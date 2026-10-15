# Selected On-Chip Reads and Definition Ownership (R1b)

Status: the bounded R1b.1 proof and ordered materialization components have
passed independent code review. Default activation is withheld; see the
activation boundary below. R1b.2 remains separately gated. The proof
requirements below are mandatory, not optional extensions.

## 1. Baseline and objective

Continue from accepted R1a: 130 complete, 137 refused and six construction
failures in the unchanged 273-case catalog. Its frozen source digest is
`57471dfa295bfa23300f733dd9336e53a7f9ab2415054992f5afce9fce52307d`.
Keep TileLang 0.1.12, TileSight `75428c41b7a1127497151a3db4316a1223d342cf`
and the fixed TileOps snapshot. No GPU measurement, upstream patch, kernel-name
dispatch or catalog replacement belongs to this stage.

The recovery target is `batchnorm-infer-f16-c256-s8192`. This identifies a test,
not an implementation rule. `mamba-state-passing` remains a negative boundary
case: selection alone cannot prove its physical replication or state recurrence.
Do not claim a recovery until source facts, official consumption and complete
model/report output have all been checked.

## 2. Facts established from the actual analysis input

The investigation captures planned-middle TIR, not the original PrimFunc saved
as `kernel.tir.txt` by the catalog tool. Both inspected planned-module digests
match the R1a reports. Device CUDA is corroborating evidence only; it is not a
new parser input or a source of measured costs.

| Property | BatchNorm inference | Mamba state passing |
|---|---|---|
| Shared producer | Full 256-element `scale` and `shift` writes | Full four-element `scale_shared` write |
| Selection | Both shared arrays indexed by `bx // 8` | `scale_shared[c]` bound before a parallel update |
| Unique selected source elements | One per array per CTA | One per temporal iteration |
| Executed selection reads | 128 threads times eight serial iterations: 1,024 per array | Binding executes on 128 physical threads; consumer has 64 logical lanes |
| Additional prerequisite | `sc` binding feeds both producer stores and must not be evaluated twice | Physical replication and register recurrence need separate proof |
| Region form | Element nests followed by a one-trip serial Loop; no Pipeline | Temporal state-carry loop |

For BatchNorm, current substitution duplicates the `weight` and `running_var`
reads and the arithmetic defining `sc`. A selected-read fix alone would expose
this incorrect work count. Each source binding must have one evaluation owner.
The expected producer work includes one read of each of the 256 elements of
`weight`, `running_var`, `bias` and `running_mean` per CTA. Each shared array has
256 fp32 writes (1,024 bytes). Each subsequent selected read has 1,024 fp32
endpoint requests (4,096 bytes); its unique shared image still contains one
element. These quantities are not physical bank transactions or cache traffic.

## 3. Implementation gates

### R1b.1: immutable definitions in one element execution domain

Add a deferred definition record alongside `ElementStatement`, in the central
contracts module. Record the binding's SourceRef, original value, immutable
definition witness, definition-time context, ordered position, lanes, actor,
thread selection and predicates. The existing ExpressionContext remains the
only expression resolver; do not add a parallel variable-value evaluator.

Before emitting a flattened element group, build its definition/use ownership
relations from original references, including parent aliases. Admit a nontrivial
immutable Bind/Let shared by multiple element consumers only when all value
consumers have the same definition-time execution domain. Resolve a pure alias
to its defining value; do not emit another arithmetic evaluation for the alias.

Materialize each admitted definition once at its recorded definition position,
before any intervening stores, as a synthetic register value with its original
evaluation count. Consumers reference that value and count only their remaining
arithmetic. Do not move evaluation to the first consumer or compare expressions
only by printed variable names. Do not infer a CUDA register allocation from
the synthetic logical value's shape.

An identity assignment from that value to shared memory is a transfer, not a
new arithmetic evaluation: do not add a synthetic `mov` Compute in addition to
the explicit Store unless the source actually requires separate computation.
Conversions remain explicit and charged once at their source evaluation point.

The first admitted definition family is narrower than arbitrary same-domain
reuse: definitions contain pure arithmetic, parameters and reads from global
inputs with a proved stable evaluation window only. Inventory effects over the
whole captured function. For this first gate, reject any possible global write
or opaque effect before or within the activated group; writes after its last
consumer are permitted. Group writes must be shared/private, disjoint in address
space from global reads. Distinct parameter Buffer.data identities do not prove
runtime nonaliasing; generated CUDA `__restrict__` is not a new proof source.
A later output write may alias an input without invalidating an already
materialized value. Supporting preceding writes would additionally require
read-version and known-content-substitution handling. On-chip reads, mutable
scalars and an unavailable read-stability proof are excluded from this gate.

Flattening serial lanes reorders execution. Before materializing a group, prove
that its stores have injective full-write maps, that distinct destination
storages do not alias, and that no group read intersects any group write.
Reads of admitted definition values refer to their exact per-lane register
values. Otherwise do not reorder/evaluate the definition as a tile. Reject the
new ownership conversion rather than duplicating its work. Tests must include
a global-input overwrite and a cross-iteration recurrence, even if extents and
statement order appear compatible.

Complete the ownership inventory before admission. Match TIR variable identity
and its unique defining occurrence, never spelling; duplicate definitions of the
same identity are unsupported. Follow alias/parent edges to all ultimate uses
in the captured function. Distinguish element value uses from binding-parent
edges, conditions, indices, predicates, attributes and opaque-call uses. Any
unclassified or external use prevents materialization. A later use outside the
flattened group must not be missed by an incremental consumer counter.

Exact domain equality includes the owning flattened group, ordered original
lane identities and bounds, temporal scope, original physical thread binding,
actor/selection and predicate context. Fresh proof-only lane names do not
establish equality. Preserve a checked per-lane identity mapping into the
logical value; equal shapes alone are insufficient.

Maintain two explicit projections from the same context: expressions needed to
prove address/control relations, and value expressions whose materialized
definition references are operands. Work counting must not expand those operands
again. Definition references are identities, not a second source of expression
truth. Expose source attribution for the defining computation and each consumer.

Initial exclusions: differing temporal/lane/thread domains; conditional or
merged definitions without one proven owner; mutable/private scalar state;
definitions used for both materialized work and control/address/call effects;
guarded definitions requiring a changed evaluation domain; and an unproved
producer initialization. Existing single-consumer handling remains unchanged.
Keep the R1a multiple-consumer safety gate until the new ownership proof applies;
never delete that check merely to admit a shared binding.

This gate does not itself claim a recovered catalog case. It must demonstrate
that BatchNorm's producer reads and definition work are counted once, and that
definition order is preserved. Any successful-case numerical change must be
explained from source work and reviewed individually.

### R1b.2: selected reads and explicit shared endpoint traffic

Extend AccessFact with a typed selected-read projection, distinct from the
existing global ValueProjection. Preserve:

- physical storage and effective layout;
- logical source value/version and dominating producer;
- source occurrence and definition-time execution domain;
- original and normalized index expressions;
- unique selected footprint and executed read count separately;
- selected logical value shape and its consumer mapping.

Admit only in-bounds, statically proved affine/constant selections from a fully
initialized shared buffer in the same actor/physical participation domain.
The existing exact image proof may establish a selected image cardinality;
unknown cardinality is not a full-buffer read. A full compatible writer must
dominate the selection, with no intervening overlapping mutation. A prior
barrier is retained; it does not substitute for initialized coverage.

For this first shared-read family, require a source `storage_sync("shared")`
after the complete producer and before the selection, participating uniformly
over the full CTA. Match the existing recorded source effect and structural
scope, not an emitted sync name. The producer must also cover the full CTA's
proved physical participation; missing, divergent, subgroup-only or cross-actor
barriers do not establish this proof. Treat this as an intentionally narrow
source happens-before rule; do not generalize it to async completion or rings.

The source investigation found that the existing shared barrier is recorded as
an effect (`recorded_unproven`) with no neutral operation product. Therefore it
is not sufficient to cite its presence in the current output. Add a typed
full-CTA initialization witness linking producer events, the exact barrier
SourceRef and the selected reader. Promote that proved source barrier into a
public Sync at its serial source boundary, with source attribution, so the final
Program retains Store -> Sync -> selected Load ordering. Do not invent an async
arrival, extrapolate a barrier from array names, or assign a measured latency.
The official Sync cost policy remains unchanged and its approximation visible.

Do not change the meaning of `coverage="full"`. Add an explicit containment
proof for selected reads instead of relabeling them as full coverage. Existing
full-write and recurrence validators keep their original contracts. Initially
reject ring buffers, partial writers, cross-actor selected reads, conditional
selection domains and periodic selected transfers. Ordinary sequential scopes,
including serial Loop bodies, are supported only when initialization and value
versions are proved in that scope; new cross-loop state is not inferred.

Each distinct selected map gets its own operand occurrence/value. Identical
reads within a single expression may use the established CSE rule; distinct
maps from one buffer must not collapse through name-based input deduplication.
Selection footprint must not scale the following arithmetic or reduction.

For newly admitted shared element producers, emit arithmetic into a register
value followed by an explicit shared Store. For selected reads emit a public
Load from shared to a synthetic register value, followed by the unchanged
consumer computation. Explicit bytes are `executed_elements * element_bytes`,
not `unique_footprint * element_bytes`. Synthetic values do not alter physical
shared allocation or replace final device launch/shared facts.

## 4. Official Program emission boundary

Public `KernelBuilder.copy` rejects unequal source/destination element counts.
Its `mapped` descriptor does not price selected shared transfers. Public `Load`
and `Store` accept explicit bytes and logical reads/writes. Use those public
contracts; do not call private `_record`, pad a copy to fake equal sizes, invent
a new cost model, or send a fake compute/sync placeholder to analysis.

Use one concrete construction strategy: a typed public-Program expansion of
legitimate Builder products, as demonstrated by the persisted target probe.
There is no alternative skeleton/placeholder construction path.

1. Prove source selected-access and producer contracts in the neutral program.
   Register selected mappings as typed operand occurrences, not name-only
   `mapped_inputs`. A selected consumer temporarily retains its legitimate
   physical source operands in the Builder Compute spec; no byte cost from that
   intermediate Program is analyzed or published.
2. Before Builder construction, check that every operation needing an expansion
   belongs to an ordinary serial scope. Refuse a Pipeline-owned expansion. This
   prevents Builder from deriving periodic relations from a partial projection.
3. Builder constructs real Compute/global transfer products, buffer declarations
   and normal serial structure. Record exact returned identities. Preserve a
   table from each typed operand occurrence to the returned spec operand; do
   not recover the mapping by sorted buffer names after construction.
4. For selected inputs, insert public Loads before the consumer and replace
   both Compute.reads and SemanticOpSpec.operands with the corresponding
   synthetic register values and checked maps/shapes/dtypes. For a shared-output
   computation, change both Compute.writes and SemanticOpSpec.result to a
   synthetic register value, then append the public Store to the original shared
   logical output. Identity assignments become direct transfers with no dummy
   Compute. Conversion work is preserved exactly once.
5. Rewrite only affected serial leaves into public Sequence expansions. Recursion
   through a serial Loop preserves trips, all boundary fields and surrounding
   order. Existing unaffected regions and Pipeline objects remain unchanged.
   Add logical register declarations without changing any physical shared Buffer
   declaration. Construct and validate only one final EmittedProgram.
6. Validate unique operation identities, declarations, source facts, references,
   spec/reference agreement, source ordering and complete attribution. New IDs
   are deterministically derived from the source operation plus occurrence role
   and checked for collisions against all Builder products. No intermediate
   marker or unattached value may reach analyze().

The initial admitted transfer expansion has an actual defining/consuming
Compute product; an identity assignment Store can attach to an already
materialized definition's product. Reject a transfer-only region with no such
product before Builder construction. This is a declared boundary, not a reason
to create a fake seed Compute/Sync. Periodic dependency, buffer-slot and resource
order rewriting remain outside this gate.

Central contracts must include SelectedReadProjection (source access, producer
identity, synchronization witness, mapping and logical value), SharedWriteProjection
(original write and register-result projection), and per-emitted-product access
records. These are target projections of proved AccessFacts, not a second parser.
The barrier witness and emitted Sync use the same recorded source effect; they
must not introduce a second scan or independent synchronization interpretation.
Each original selected shared read belongs to its emitted Load; each original
shared write belongs to its Store. The Compute has only the synthetic register
accesses for those operands/results. Never attach the same physical write to
both Compute and Store, or charge the selected read again on its consumer.

Neutral initialization/version checks use the original semantic operation facts;
final emitted-product validation checks the expanded accesses and value chain.
Report the distinction explicitly rather than copying a neutral operation's
entire access list onto every product. Preserve a single source of proved
physical access information throughout the projection.

Sequence ordering supplies completion ordering for this admitted scope; no
new cross-region overlap is claimed. A region containing only new memory
products must either be assembled completely through public contracts or remain
explicitly unsupported, never acquire a fabricated seed operation.

Model and joint paths consume the same final EmittedProgram. HTML, CSV and
Perfetto use the same one-to-many source mapping: binding computation, shared
store and selected load must have distinct operation IDs and explicit origins.
The report distinguishes endpoint request bytes, unique footprint and unknown
physical bank/broadcast behavior. Aggregate on-chip traffic can remain unknown
when the upstream compute contract marks internal traffic unknown.
Tests must confirm residency and physical shared capacity remain unchanged by
logical selection values, and preserve the `unchecked_registers` limitation.

## 5. Tests and acceptance

Before each implementation gate, obtain independent review of its detailed
contracts and tests. After implementation obtain independent code and result
review. If investigation changes the scope, return to plan review first.

Definition tests: two consumers of one binding; aliases; two independent but
identical-looking definitions; possible input-alias writes before or within the
group (reject), and after all consumers (accept); mismatched lanes/actor/loop/
predicate; mixed control/address/value use;
guarded shared definitions; and preserved definition SourceRefs. Verify exact
source read and operation counts, not just whether analysis returns latency.
Include identity assignment and dtype conversion to detect spurious move work
and duplicate conversion costs after definition materialization.
Include a parent diamond: one definition feeds two derived bindings, each used
by a different store. The parent executes once and both child computations
remain present; transitive use discovery must neither duplicate nor erase work.
Also test a later/external consumer after the flattened group, cross-iteration
mutation, physical aliases with different value names, and equal-sized but
different lane mappings.

Selection tests: one value broadcast to many lanes; two distinct maps from one
buffer; repeated map within one expression; selected read after full writer;
uninitialized/partial producer; intervening overwrite; out-of-bounds selection;
layout mismatch; guarded and cross-actor selection; different temporal versions;
and rejected periodic transfers. Check that the consuming arithmetic retains
its original workload. Check explicit shared Store and Load traffic/cost with
the pinned official oracle, including unknown aggregate internal traffic.
Include missing, divergent and subgroup-only barriers; retain original physical
AccessFacts on only the appropriate final transfer products.

Target composition tests: normal path unchanged; new products in a Sequence and
a serial Loop; multiple expansions of one source; no marker operations; all
direct and Builder product IDs attributed; final Program validates; ordered
producer Store -> selected Load -> consumer completion in official traces.
Include an unsupported transfer-only region and an operation-ID collision.

Catalog target: BatchNorm must recover without duplicated producer work or
unpriced shared endpoints. Mamba must not be admitted by selection support alone.
Run 396 baseline tests, the new tests, five example bundles, synthetic joint
tests and the unchanged full catalog. Preserve the two historical observation
version skips; no fresh measured-accuracy claim. Verify all 130 baseline
successes and separately explain any change in predicted work or latency.

Freeze source before each final acceptance run. During that run only compare,
record and independently review; do not repair the frozen implementation.
Keep generated-code hash differences explicit and runtime identity matching
strict. No commit or push is included in this workstream.

## 6. Expected ownership

`semantics/contracts.py`: definition, selected-access and transfer contracts.
`semantics/context.py`: existing resolution plus explicit materialized operands.
`semantics/analyze.py`: ordered definition and access interpretation.
`semantics/operations.py`: counting without re-expanding materialized operands.
`semantics/accesses.py`: bounds, containment and source/target consistency proofs.
`semantics/program.py`: version/initialization validation without a second parser.
`emit.py`, `semantics/emission.py`: public serial composition and product attribution.
`report.py`: expose the same facts where existing tables lack the fields.
Focused tests belong beside existing semantics/emission/report tests.

Do not spread selected-read inference across reporting, runtime feedback or the
official backend. Additional gate-specific detail must be reviewed before code.

## 7. Review disposition

Independent plan review initially withheld implementation approval because
definition-time value versions, cross-iteration independence, complete consumer
ownership, source synchronization and product-access ownership were underspecified.
The amended plan closes those design gaps for the bounded R1b.1 definition gate.
Its implementation is approved; this is not code acceptance or a coverage gain.
The final review amendment requires local read stability rather than an inferred
whole-function noalias guarantee, including alias-before/within negative tests
and alias-after positive tests.

R1b.2 still requires separate implementation-plan approval for selected transfer
composition, full-CTA barrier promotion and final emitted-product validation.
The public target probe demonstrates feasibility only. The corrected source
receipt records the frozen TileOps commit and digest and preserves the finding
that the current barrier is evidence-only, not an emitted operation.

### R1b.1 proof and value-projection slice

The first implementation slice centralizes the whole-tree definition/use/effect
inventory, collects optional deferred binding records through the existing
visitor, and proves stable same-domain ownership. It does not enable definition
materialization in the normal emitter. A separate value projection allocates
opaque operand identities internally and reuses the existing ExpressionContext;
only an original Var alias with an exact parent witness can share an operand.
Source contexts remain unchanged for address and control reasoning.

Independent code review found and closed four admission gaps: predicated loads,
private reads hidden by substitution in a single-consumer parent, collisions
with source scalar parameters, and unjustified identity sharing between distinct
definitions. The reviewer approved the corrected proof/projection slice. Actual
planned BatchNorm records prove ownership of `sc` and its two producer stores;
Mamba's reached groups have no applicable candidate. Both retain their prior
selected-read refusal. These observations are not new end-to-end recoveries.

The next implementation boundary is ordered materialization and consumption of
the projected operands. Preserve source event order, one producer per logical
value and complete attribution. Zero-work roots (literal or free-parameter
bindings) must remain scalar facts or be explicitly refused; they cannot create
unproduced register operands or fabricated move computation. Identity stores
and explicit conversions require separate count assertions before activation.

Frozen verification of this proof/projection slice on 2026-10-15: 438 tests
passed and two historical observation-version tests were skipped, in 129.78
seconds (132.85 seconds process wall time). All 54 source/test Python files
matched their pre-test hash manifest. No catalog scan or coverage gain is
claimed for this non-enabled slice; accepted catalog coverage remains 130
complete, 137 refused and six construction failures.

Materialization must also prove logical-value coordinates, separately from its
execution domain. In the observed BatchNorm producer, execution lanes `(tx, c)`
have shape `(128, 2)`, whose row-major index is `2*tx+c`, while the shared write
uses `128*c+tx`. Equal element counts do not justify an identity copy. The next
implementation design must select a source-proved canonical value layout or
retain an explicit full permutation, with actual access-map evidence. It must
not convert `_logical_access` zero indices into a claimed identity map.

### R1b.1 ordered materialization gate

This gate enables single evaluation of proved definitions. It does not enable
selected shared reads, promote barriers, or expand periodic scopes. BatchNorm
is expected to retain its subsequent selected-read refusal at this gate.

Activation status: **withheld**. The first activation impact audit found new
refusals among previously successful cases. The default `_parallel` route has
therefore been restored unchanged. The component is tested through explicit
test-only integration; it is not a runtime option or a fallback. Releasing the
component requires a separately reviewed activation boundary and comparison of
all accepted cases. This prevents a bounded target implementation from silently
becoming a wider rejection policy.

**Proposed admission (not active).** Inspect the whole-tree inventory for candidates before changing
the existing element path. Groups without candidates retain the current path.
For candidate groups, collect deferred definitions and stores, prove ownership,
and preflight target representability before constructing operations. A failed
proof or unsupported target is a typed refusal, not a return to duplicated
evaluation. Existing successful cases affected by this rule require an explicit
regression audit; historical success is not permission to bypass the proof.
For this first target gate, destinations must be shared allocations; global
operands must cover their complete logical shape with a proved coordinate map
identical to the canonical map. Subtiles, broadcast and permutations remain
outside this gate. Additional nontrivial bindings outside the proved connected
definition components are refused, even if they have one consumer. Only
literal/free-parameter roots and original alias chains may remain inline there;
their own source events produce no operations. This prevents silently moving
an unrelated computation to a consumer and losing its definition-time owner.
Candidate seeds count only distinct final value-store consumers; non-value uses
remain part of ownership proof and are never dropped. Pure address/metadata
bindings can remain source facts without products, but only if their original
transitive definitions contain no memory reads or nonlocal effects. Declared
input contents must not erase a real load or its workload.

**Ordered representation.** Maintain a typed materialization plan separate from
the value projection. It records original witnesses, contexts, source positions,
execution domains, logical coordinates, operand classifications and products.
Reserve binding source events at their original flattening positions for these
groups only. Merge definitions and stores in source order. Finish each event
exactly once with its actual products; aliases have no products. Do not append
binding events after all store events or invent output IDs.

**Coordinates.** Select a proved full destination map as the canonical value
layout, retaining the original execution domain separately. All destinations
and producer operands must have proved compatible maps; equal cardinality does
not establish compatibility. For BatchNorm the canonical shape is `(256,)` and
coordinate is `128*c+tx`, not the row-major index of execution shape `(128,2)`.
Synthetic value accesses must carry actual expressions and provenance. This
gate refuses unproved reshapes or permutations instead of introducing implicit
copies. Global loads continue to preserve their original physical access facts.

**Evaluation.** Original contexts remain authoritative for addresses, control,
participation and source provenance. Only work expressions use the existing
definition value projection. Associate opaque projected symbols with actual
produced operands or inline scalar facts. Reuse the existing expression
evaluator and operation vocabulary; do not replace the walker's source context
with a work-only context. Shared element preparation and operation construction
may be factored out, with the no-candidate path covered by regression tests.
Before work counting, replace each distinct physical global read with an
internally allocated typed value symbol. Reuse that symbol only for the same
buffer data identity and equivalent access. TVM structural equality may equate
loads from distinct same-shaped buffers, so it is not sufficient for value CSE.
This projection is local to the new component; original load occurrences,
addresses and source facts remain intact. The existing general counter is not
modified by this gate. Consumer access facts carry the consumer's source, while
nested load-projection provenance continues to identify the producing load.

**Zero work and conversion.** Original aliases reuse their parent binding and
emit no operation. Literal and free-parameter roots, including alias chains,
remain inline scalar facts. A pure global load materializes through its Load
alone. A nonzero arithmetic definition owns its loads and one Compute. An
identity assignment from a produced register to shared memory emits a Store,
not an extra Compute. Literal-only shared assignments remain unsupported by
this gate unless a separately proved target representation is available. Never
create writerless registers or artificial `mov` work. Loads use source dtype;
an explicit conversion is counted once, with no second representation cast.

**Verification.** Cover definition diamonds, aliases before and between uses,
inline scalar roots, pure loads, one-time casts, identity Store traffic, exact
BatchNorm coordinates and 256 producer evaluations, equal-count map mismatch,
source event ordering, and complete product attribution. Retain existing
ownership negatives and all no-candidate/R1a behavior. Independently review the
plan before activation, then review code and freeze tests. Compare the five
examples and all 130 accepted catalog successes before claiming this gate
accepted. No new coverage or runtime accuracy claim follows from this gate alone.

### Validation status and remaining boundaries

The frozen component has 465 passing tests and two unchanged historical
observation-version skips. Actual BatchNorm producer integration is exercised
through a test-only walker: four Loads, two Computes and two Stores, with the
original event order and 256 producer evaluations. The selected shared read
still refuses; this is not an end-to-end BatchNorm recovery.

The attempted activation impact audit found nine previously successful cases
rejected by ownership checks: two involved value/control uses, three involved
preceding writes or opaque effects, and four involved on-chip read versions.
Candidate discovery was subsequently narrowed to distinct final value-store
consumers, but the hypothetical activation audit has not been repeated with
that change. No numerical reduction in activation regressions is claimed.
The production element route is restored unchanged. The complete frozen scan
still has 130 complete, 137 refused and six construction failures out of 273.

Next gates are (1) a reviewed activation/eligibility contract which does not
turn this bounded conversion into a wider rejection policy, and (2) separately
reviewed selected shared reads with producer visibility and explicit transfer
consumption. The legacy expression counter's distinct-buffer equality issue
is a separate finding; the component-local read-symbol projection does not fix
the default counter. Final acceptance records findings without changing code.

Exact comparison detected a second legacy counter issue: a mixed floating-dtype
tie is resolved through set iteration. A minimal hash-seed probe and public
Builder replay reproduce both `var_mean` phase timings exactly. This is not
attributed to random TileSight costs or dismissed as numerical tolerance. The
report omits the selected `compute_dtype`, which must be addressed together with
a deterministic source-grounded selection policy in a separate corrective plan.
