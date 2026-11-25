# Experimental operation frontend (S1–S5)

This opt-in path does not replace `profile_staged_request`. It reads the captured
middle IR directly and creates stable source/instance identities. `analyze_s3`
stops before representative selection; `analyze_s4` adds scenario selection and
`analyze_s5` adds operation work profiles. All stop before dependencies and
backend assembly.

| Stage | Reads | Produces | Does not do |
|---|---|---|---|
| S1 | Middle IR, call vocabulary, input declarations | Statement/operation inventory, typed expression occurrences, source identities, buffer views and WS evidence | Resolve addresses, price operations, expand loops |
| S2 | S1 branches and literal predicates | Selected edges, inactive source records, condition attachments | Choose representative rounds or data-dependent branches |
| S3 | Selected tree, definitions, declared input values | Versioned execution contexts, operand values/addresses, symbolic or exact thread domains | Generate dependencies or fill work quantities |
| S4 | S3 source tree, contexts, resolved facts and launch domains | Representative scenario, model definition/context view, selections and work variation references | Bind work quantities, expand loops, solve dependencies |
| S5 | S4 operation facts, effective guards, axis domains and variation references | Local quantities, per-axis work profiles, bounded totals/means and slice interface | Change contexts or actors, expand operation graphs, solve dependencies |

`frontend/contracts.py` defines the records. `source_operations` retains the
source inventory; `operations` receives S3 facts. Selected branches retain their
source shells with an explicit `selected_edge` in this first implementation.
Consumers must traverse the selected view, not concatenate both source arms.

Known symbolic addresses are distinct from unknown data values. Buffer storage
identity and view layout are separate. An address locator is not a data read;
loads inside its index still are. Expressions retain native typed IR in memory;
JSON expression strings are display fields, never a semantic lookup key.

Context propagation uses enter/children/exit traversal. A sequence consumes its
predecessor's definition and memory versions. Branches keep isolated versions and
guarded joins; loops predeclare recurrence headers and retain zero-trip exits.
Only proved scalar local `x = x + constant` recurrences are closed symbolically.
Other loop state remains explicit. The path does not execute or expand a loop.

WS hints and confirmed scope evidence are distinct. Compiler markers or static
thread partitions with a common barrier slot and contribution/wait roles mark a
scope. A shared barrier allocation alone is only a candidate hint. Generation
pairing, symbolic slot-domain closure, named-barrier coupling and full WS
grouping are not implemented here.

## Validation

Run in an environment containing the pinned TileLang version:

```console
python -m pytest tests/test_frontend_s3.py tests/test_frontend_s4.py -q
python tools/frontend_s3_scan.py --suites examples baseline tileops-v0.1.0 \
  --compare-existing --output /new/unique/output --jobs 8 --timeout 180
```

The two TileOps catalogs are fixed independently: `baseline` is commit
`ec7637d9bc886aceb861a4c99782ac9b42c614cf`; `tileops-v0.1.0` is
`f7e03a75943550060729167a54f8bfe2f9f242d3`. Each case runs in its own process,
preventing one checkout's Python imports from contaminating the other. The
catalog's factory, parameters and supplied input values are reused without Op
dispatch or autotuning.
The existing full-scan deferrals remain explicit `deferred` rows. A focused
`--case` or `--include-deferred` is required to probe them.

Reports separate entry/capture failure, timeout, source-inventory/context
invariant failure, unresolved semantic fields, and old/new precision/value
differences. The optional old-path comparison is read-only and never populates
the new result. It compares corresponding loop bounds and leaf-operation thread
counts; it is not a full semantic equivalence proof. The native-IR inventory audit
also checks that loops, stores and calls were not lost, and that each active
operation retains ancestor loop axes and branch conditions.

## Current implementation frontier

An executed S3 report does **not** mean all S3 capability has migrated. Shared
publication, general shared-value tracing, guarded memory joins beyond supported
selection, general recurrence solving, arbitrary pointer/view conversions and
unknown external call descriptions remain local unresolved facts. Feasibility
and dependency actor assignment are not completed. No fallback replaces these
with guessed values. S4–S7 are not invoked and no latency is claimed.

Keep this path opt-in until the independent audit and dual-catalog differences
have been adjudicated. Existing production entry points remain unchanged.


## S3 finite input queries and activation

Supplied immutable inputs can be queried over a finite symbolic index domain.
The query uses inherited stable path facts to prune coordinate candidates and
has a 65,536-visit budget. It does not clone operations or execute a loop body.
An exhausted budget, any potentially invalid index, incomplete supplied values,
unknown write version or incompatible view remains unresolved. Integer value
ranges can prove a predicate; a range never replaces a scalar with an invented
value. Range proxies preserve native buffer/storage and symbol identities.

`participants.activation` records whether the current path can execute, separately
from `count` / `exact_points`, which describe physical membership **when active**.
An unknown predicate on immutable input and logical/temporal coordinates does
not erase a known thread subset. Local state, unknown calls and thread-indexed
reads require their own participation evidence. An inactive operation remains
in the source inventory; S4 may select its enclosing branch out of the model.

## S4 representative scenarios

Use `analyze_s4(...)` or pass `--stop-after S4` to the dual-catalog runner.
The runner's optional old-path comparison always compares the source S3 product,
not a representative model against an unselected source tree.

S4 makes a separate model snapshot and preserves source contexts/definitions.
It binds CTA zero in every launch dimension, once for the entire scenario.
`scenario_cta.bind_cta_zero` consumes only S3 context axes of kind `CTA`:
`axis_id`, `lower` and `extent`. It validates the launch domain and returns the
zero coordinate bindings plus launch status. It does not query branch predicates,
loop counts, stored values or payload activity, and does not enumerate CTAs.
Unknown/invalid launch domains remain local findings; a zero-sized launch is
inactive. An empty path at CTA zero does not cause a search for another CTA.

S4 publishes the binding through `coordinate_bindings` and `scenario:0`, then
rebuilds the model contexts through S3 before ordinary branch selection. Thus
mutually exclusive CTA predicates are evaluated in the same scenario. Even a
program without CTA branches uses this binding for address/work queries. The
source contexts remain immutable; temporal coordinates remain symbolic except
in the existing representative-iteration selection evidence. Thread, logical
mask, unknown-data fallback and WS temporal policies are unchanged.

The scenario records `representative_cta_zero` and
`cta_work_variation_not_covered` as modeling assumptions. S7 forwards these
assumptions into the detached ProgramTable without reselecting a CTA. Launch
extents are preserved for whole-kernel accounting; CTA zero is a representative
sample, not an assertion that all CTAs execute its path or have equal work.

Branches are processed in source order. Exact predicates are selected first;
logical masks and physical-thread filters retain their domains. For ordinary
structural temporal branches, the first feasible iteration tuple is queried
against supplied inputs before any permitted data fallback. That tuple is only
selection evidence: actual addresses and temporal domains remain symbolic.
Modulo and bitwise temporal predicates are not assumed to be ordinary branches;
without access-variant evidence they remain an explicit topology requirement.
WS guards are not selected by the representative-round policy.

For ordinary mixed temporal/thread predicates, S4 first chooses the legal
representative iteration tuple, then substitutes it only into a model predicate.
For example, `tx + (1 << i) < 256` at `i=0` becomes `tx < 255`; S3 rebinding
derives the exact participating threads from that predicate. The source
predicate, selection bindings and evidence context remain available. Neither
operation addresses nor temporal-loop coordinates acquire these bindings.
WS predicates keep their original symbolic form.

Boolean factoring precedes mixed-domain selection: `k >= 2 and tx < 16` still
selects its temporal factor at the first round rather than seeking a later
true round. A then-only mixed filter follows the existing first-legal-path
rule; `tx < k` can first have a participating thread at `k=1`. Descendant
representative queries inherit this selection evidence without using it as an
actual execution-coordinate binding. Evidence from time-only and factored
ancestor choices is inherited as well. Once a round is fixed, a subsequent
empty thread filter cannot select a different round to become nonempty.
The selector and contract validator use the same evidence reader to reject
contradictory choices. Numerical-factor selection can be followed
by thread-domain specialization; both decisions are retained in the selection
history. Unknown relevant iteration domains remain requirements.

Every selection rebinds through the S3 builder, including successor definitions,
merges and loop exits. A selected arm exports values, not its scoped conditions.
Modeled source guards are retained for audit and removed from effective model
constraints. Selection snapshots keep the evidence context and definition view
available after later revisions. No original S3 records are mutated.

Per-operation `work_variations` records temporal domains and free-axis references
in operands, nested counts and participation. These are inputs to S5, not bound
work quantities. Unknown operands remain listed. No S5/S6/S7 parser is called.

### S3 provenance consumed by S4

Operands expose `attribution`; branches expose `predicate_attribution`. Both
record value axes separately from address axes, numerical data reads, unresolved
semantic sources and unresolved recurrences, together with context revision.
An unknown numerical value does not imply incomplete provenance. Conversely,
unknown calls/effects or an unmatched private-memory definition are not evidence
that a predicate is merely numerical. This information does not replace physical
participant domains or resolve the value of shared memory.

The attribution query walks a memoized definition graph. It retains conditions
of guarded definitions and matches stores to the queried element before treating
them as covering writes. For numerical arrays, uncertain element aliasing unions
possible value origins and is reported separately as address uncertainty. This
does not prove a value or erase possible thread/loop origins. Private integer
state with unmatched definitions and pure unresolved state recurrences remain
incomplete. It does not replay loop iterations. A solved coordinate recurrence
takes precedence over the original memory-read syntax.

Write scopes come from registered operand effects. Source operands and address
index reads are not destinations. Opaque calls invalidate nonlocal allocations
and all local allocations whose pointer is exposed anywhere in the source,
including through casts; unknown pointer targets disable narrowing. Unregistered
calls remain unexplained even when their possible write scope is bounded.

Registered memory effects union possible source-region origins, scalar value
arguments and any destination state not proved overwritten. Write coverage
requires matching storage identity as well as layout and element containment.
Effect-local conditions retain an unresolved provenance obligation. A positive
loop extent permits dropping an entry value only for an unconditional covering
last store in a loop without early exits. None of these attribution rules
execute memory transfers or substitute numerical data into addresses.

S4 closes representative-loop queries over the predicate's relevant axes, their
domain dependencies, and connected path constraints. Unrelated surrounding loops
need not have concrete extents. A coordinate used only in an input address may
be bound temporarily to query supplied values; it is not by itself evidence of
a structural branch or a global CTA constraint. Exact supplied input values may
select an inactive branch at CTA zero, but never reject that CTA in favor of
another. All operations share the same zero-CTA context.

An ordinary predicate unresolved specifically as `symbolic_recurrence` that
did not enter the existing numerical or representative path may record
`representative_query_request`. Other failures (including unknown call results)
do not trigger this retry merely because their provenance mentions a header. Its candidate
axes come from loop-header provenance, including state whose temporal axis is
absent from `value_axis_ids`. This request is not a predicate classification or
proof of truth. S4 tries successively wider relevant temporal contexts, starting
with the innermost header, and selects a branch only if the query becomes a
literal. Remaining physical-thread conditions are not selected as a whole.
The query retains existing legal-coordinate and inherited-choice constraints;
it never rewrites operation address or dependency coordinates. Known predicates,
WS branches, election conditions, periodic selectors and protected source-only
slot/phase recurrences keep their existing handling. If the query fails, the
original classification and fallback policies still apply. Broader S4 ordering
and re-analysis changes are deferred under FE-06.

Complete ordinary numerical predicates may use the recorded first-arm model
assumption after exact queries. This does not assert runtime truth or uniform
physical participation. Thread predicates, logical masks, WS branches, direct
periodic coordinate predicates and incomplete semantics retain their separate
handling. Thus `a[k % 2] > 0` is a numerical predicate, whereas `k % 2 == 0`
is a periodic coordinate predicate. Modeled guards remain in source provenance
and are removed from effective constraints when S3 rebuilds the selected model.

An unresolved enclosing numerical activation is a path premise, not another
expression that must be evaluated before selecting an inner temporal branch.
Established structural constraints still restrict feasible representative
coordinates, and unresolved activation remains recorded on retained operations.
The source S3 comparison does not certify S4 policy equivalence: acceptance must
also compare selected arms and representative evidence at matching source nodes.

### Shared publication and cluster descriptions

S3 records a shared-memory publication snapshot at a proved full-CTA shared
sync. Bounded element queries preserve writer identity and bind writer
coordinates separately from consumer coordinates. A literal is returned only
when all covered candidates agree. Different known values restore the consumer
index's value dependency. Pure unknown numerical data retains the existing S4
numerical-path policy; that policy is not proof of uniform runtime participation.

Coverage requires compatible compact views, a unique writer per element,
finite proven writer coordinates and no intervening unpublished writes. Missing
elements, competing writers, explicit strides without injectivity evidence,
parallel writers, active-loop backedges and unexplained effects retain the
original unresolved provenance. Named/partial/grid/cluster sync does not silently
become a full-CTA publication. No loop body or dependency event is cloned.

Registered cluster rank uses inherited cluster dimensions and CTA coordinates.
Cluster synchronization is recorded as protocol semantics. The fixed
`tileops::cluster_load_u32` helper has a remote shared read effect and peer-CTA
operand; it never returns the local shared element as the remote value. This
description does not implement cluster-wide dependency scheduling.

## S5 operation work profiles

### Ordinary Boolean factors and model conditions

S3 and S4 factor conditions by Boolean expression, not by nesting depth. A true
conjunction (or a false disjunction) contributes separately required literals;
negation changes polarity. A true disjunction stays a disjunction. CTA legality,
thread restrictions, logical masks and temporal representative choices must
not absorb unrelated data predicates from the same expression.

Ordinary participants retain `candidate_domain`: the physical domain satisfying
proved factors, with its remaining `residual_guard_refs`. Its count is an upper
bound on participation, **not** an execution count. Existing `count` and
`exact_points` continue to describe final membership. Unknown data must not
erase a known `tx < 256` restriction, whether written in another branch or in
the same `and` expression. WS keeps its previous participant contract.

S4 separately records full attribution and numerical predicate-role evidence.
Value origins exclude coordinates used only to select a definition or shuffle
lane; full control/operand provenance remains unchanged. Lexicographic value
comparisons with an equal-value index tie breaker are ordinary numerical
selection. Coordinate comparisons with unknown bounds remain domain guards.
Unexplained call effects are not eligible for numerical fallback.

For mixed conjunctions, S4 records each numerical/temporal choice and creates a
model-only residual predicate. It preserves both source operation identities
and source reachability. Contexts, branch result merges and S5 use that same
residual predicate; S5 never re-applies removed source factors. This adds no
synthetic memory operations or costs and does not expand loops. These model
choices are disabled inside WS.

During ordinary S4 selection, condition facts and provenance are queried on
demand. Complete operation values, participant domains and operand attribution
are materialized once for the final model revision before returning the stage
product. Intermediate rebindings have no downstream consumers. Equivalent resolved physical domains share an enumeration
cache; residual activation guards remain separate and are never cached away.

S4 owns one `ScenarioView` for the selected model. All selection policies and
loop-count models publish through the same refresh boundary; selection evidence
uses isolated snapshots. Unchanged structural subtrees can replay their closed
context/definition products when their complete incoming context and external
references remain valid. Replay does not reuse value-query results: each graph
revision creates fresh query, attribution and WS control-use analysis. Current
contexts and publication witnesses carry the current revision, while historical
selection evidence remains unchanged. Removed branches leave no definitions in
the current graph.

For an ordinary unresolved participant filter, S4 applies its existing
`ignore_unresolved_condition` model immediately after exact and representative
queries fail, rather than waiting for all other branch selections to stabilize.
The assumption admits all threads in the remaining candidate domain: separately
resolved Boolean conjuncts and enclosing thread restrictions remain effective.
This is a modeled first path, not a proof that the source predicate is true or
that its operands are constant. The selection records ignored terms, source
reasons, revision and an overestimation warning. Election and periodic guards
retain their existing protections; WS retains its separate selection policy.

A change inside a loop invalidates the whole enclosing loop, including headers
and backedges. This deliberately conservative first implementation can still
repeat substantial work in one large loop. It does not promise to remove the
TopKTopP timeout. A newer shared publication can inherit an untouched element
through a proved first-round loop-entry edge; an unbound or later round cannot
borrow that entry value. Representative coordinates remain query-local and do
not replace symbolic operation addresses or dependency coordinates.

Ordinary input-table queries bind supplied scalar shape parameters before
checking the table's shape. Registered scalar streaming-load helpers expose a
single read and a returned data value; S5 counts the returned scalar width.
Neither rule licenses execution of arbitrary external functions.

### S0 expression control-flow normalization

The experimental entry first exposes lazy `tirx.if_then_else` expressions as
ordinary branch nodes. Each arm defines an analysis-only temporary; S3's existing
versioned definitions merge those values at the branch exit. The consuming store
or call remains after the merge. There are no temporary memory allocations or
synthetic arithmetic costs, and no loop is expanded. Eager `Select` is unchanged.

S0 builds an occurrence overlay over the immutable captured IR. Original
expression paths remain source-operation identities; synthetic uses have
distinct paths. The report's `normalizations` records connect the source
expression, branch, condition, arm nodes and result symbol. The source inventory
audit checks both retained expressions and explicitly normalized source calls.

Attribute values have an explicit purpose shared by S0 and S1. The
`threadblock_swizzle_pattern` configuration and `reduce_scope` value are metadata: S0 preserves their
expression tree without lifting branches, and S1 retains its expression/source
records and scope `value_role=metadata` without creating runtime operations.
Its body is still traversed normally. Unclassified attributes keep the existing
execution treatment; in particular, `thread_extent` still feeds context analysis.
This is not a blanket exemption for `tvm_tuple` or for operations with no cost.
Runtime barrier/commit/sync calls remain synchronization operations with protocol
operands and execution contexts; S5 marks them `dependency_only`. Their protocol
relations remain the responsibility of subsequent dependency analysis.

### Explicit collective and matrix operand contracts

`frontend/intrinsics.py` describes the pinned TileLang allreduce and PTX MMA
signatures. It does not import a legacy parser or supply timing/work rules.

- `tvm_thread_allreduce` retains its value inputs, input predicate, scalar output
  locators, and reduction-axis arguments. `reduce_scope` retains the reducer's
  formal symbols, result expressions and identities as metadata; the operation
  references the nearest matching scope. A false input contributes the identity,
  rather than suppressing the collective's output. Missing reducer/invalid
  signatures remain diagnostic. Only the output buffers acquire effect versions;
  output locators, including lowering-inserted Boolean casts, do not read data.
- `ptx_mma` retains shape, layouts, precisions, pointer/index pairs, saturation
  and optional bit operator. A/B are read, C is read/write. Its effects remain
  conservative at storage granularity until fragment-region mapping is available.
- Packed unsigned comparison helpers are pure numerical calls with checked word
  signatures. `tileops::store16(dst, src)` is a synchronous 16-byte transfer with
  distinct read/write targets. Recognizing these effects does not infer a cost.

### Conditional-loop preservation

S1 inventories `While` separately from counted `For`. Its condition executes at
entry and on the backedge. S0 consequently does not lift a lazy condition's
evaluation outside the while; the expression and its local operand guards remain
attached to that condition. No loop body is expanded.

S3 supplies an analysis-only temporal iteration axis, loop-header/exit memory
versions, and the condition-true premise inside the body. Except for a literal
false condition, the extent remains unresolved and is reported explicitly as
`conditional_loop_extent_unresolved`. Neither a one-pass exit value nor a count
of one is inferred. Finite-for summaries and shared-publication queries cannot
silently cross this unresolved boundary. S4 preserves the domain, and S5 can
report an unresolved work count. Binary-search termination and changing sequence
boundaries still need a separate value/count solution; structural recognition
alone does not establish that capability.

S0 does not choose paths or solve conditions. The generated branches use the
same S2-S4 policies as statement branches: numerical representative choices are
reported as model assumptions, while physical participation, logical masks and
WS guards retain their respective treatment. Source reachability is preserved
even after model selection. An unknown external predicate remains subject to
the existing semantic/provenance requirements; exposing it does not explain it.

This changes the model for formerly hidden numerical value branches: a selected
representative arm supplies work and values, instead of S5 independently
rejecting its unresolved local guard. It does not assert that the selected arm
is the runtime path for every element.

Use `analyze_s5(...)` or `--stop-after S5`. S5 creates a new operation-work
snapshot; S4 structure, contexts, participants and representative choices remain
unchanged. Production analysis is not routed through this experimental path.

`frontend/work/rules.py` maps registered semantics and resolved operand metadata
to per-invocation quantities. Address/value construction and synchronization have
an explicit `dependency_only` disposition. Unknown externs are not assigned zero
cost. Tile quantities already cover physical participation; scalar memory uses
access lanes and effect predicates. Unknown values/offsets do not block known
byte widths, but an unresolved extent does not become a known count.

`frontend/work/numeric.py` registers per-call numerical quantities independently
of operand values and execution counts. Fast reciprocal uses `reciprocal_count`;
fast/IEEE division uses `division_count`; IEEE add/multiply use `flops`. Packed
min/max, multiply, absolute value and unsigned comparisons count two logical
lanes per call, not two hardware instructions. Quantities retain dtype,
arithmetic mode, rule identity and, for IEEE calls, the rounding mode and operand
reference. Invalid signatures remain unresolved through the S1 semantic contract.
These rules add neither argument memory work nor thread/loop multipliers:
BufferLoad operations own reads, and profile integration owns execution counts.
They describe work, not backend latency or throughput pricing.

Transfer work consumes the S1 `transfer` descriptor and S3 operand facts.
`tileops::store16` reads and writes 16 bytes per issuer. `tl.ptx_cp_async`
multiplies its element count by the endpoint element width, including lanes.
Its optional source predicate applies only to read bytes; destination bytes
remain unconditional because a false predicate zero-fills the destination.
An unknown predicate leaves the read quantity unresolved without invalidating
the independently known write quantity. Unknown counts are not replaced by
pointer extents. Quantities retain the endpoint, predicate operand reference
on the read side, and completion protocol; neither asynchronous completion nor
commit/wait dependencies are solved by these work rules. Address construction
adds no duplicate memory work, and commit/wait remain dependency-only rules.

The validated scalar `tl.atomic_max_elem_op` uses the existing atomic work
model: one destination-element read, one destination-element write, and one
`atomic_update_count` per invocation. The quantity records `atomic_operation=max`
and the `atomic_without_contention` resource hint. The update includes its max
comparison; no second comparison cost is added. Input-expression reads retain
their own work profiles. Unknown input values or target indices do not erase a
known element width; thread/loop multiplicity remains profile integration's
responsibility. This is a work approximation without contention, retry traffic,
or memory-order timing; it neither simulates the atomic result nor alters
dependency semantics. Existing atomic-add rules remain unchanged.

Collectives use the explicit `hardware_collective_work/v1` approximation.
`warp_reduction_count` counts whole warp/subwarp collectives, not participating
lanes, FLOPs or shuffles. `tl.warp_reduce_max` contributes one per complete
participating warp. `tvm_thread_allreduce` consumes its retained reducer,
reduction-axis operands and context thread domains. Independent reduction
groups and reducer components are counted separately. A contiguous 128-thread
group uses four first-stage warp reductions and one second-stage reduction.
Singleton groups need no reduction. Ordinary shuffle operations keep their
existing rules.

These collective quantities use `tile_invocation`: physical participation is
already covered, while surrounding loop multiplicity is integrated normally.
Exact participant subsets must form complete warps/reduction groups; a count
that happens to be divisible by 32 is not sufficient. Unsupported layouts,
vector reducers, incomplete groups and nonseparable custom combiners retain
specific gaps. No conditional control or dependency semantics are rewritten.

Each allreduce component also records its logical result writes. Cross-warp
groups include shared partial-result writes/reads and final-result publication,
with one final result delivery modeled per participant. Input expression reads
are already separate operations and are not charged again. The input predicate
selects values versus reducer identity; it does not disable the collective.
Every profile retains the `hardware_reduction_assumed` approximation. This is
not a claim that the pinned compiler emits native hardware reduction for every
dtype: shuffle/combine expansion, compiler optimization and internal barrier
timing are intentionally outside this work model. No target-architecture
dispatch or new S1-S4 contract is introduced.

`warp_mma_work/v1` consumes the existing `matrix_instruction` descriptor for
`tirx.ptx_mma`. Each complete participating warp contributes `2*M*N*K` FLOPs
for floating-point MMA, or integer operations for integer MMA. A/B logical
fragment reads use `M*K` / `K*N` elements; C contributes both a read and a write
of `M*N` elements. Precision tokens determine payload widths, including packed
INT4 and 32-bit TF32; pointer storage types and buffer allocation lengths do not
determine those volumes. Fragment storage/index references, layouts, precision
tokens and the saturation operand reference remain attached to the quantities.
Unknown index or saturation values do not prevent known work counts.

MMA uses `tile_invocation` after multiplying by the number of complete warps.
The common `work/participants.py` reader checks frozen thread facts for both
MMA and warp reduction; neither consumer reruns participant analysis. Loop
multiplicity is applied by profile integration. Fragment traffic retains its
own address space and does not introduce another global-memory transfer.
Binary dot/popcount modes, unknown precision combinations and incomplete warps
retain specific gaps. These are logical matrix/fragment quantities, not a
physical register-bank model, target ISA validation or a latency estimate.

Tile GEMM is a different granularity: its call MNK describes one matrix tile,
so S5 registers `2*M*N*K` once per invocation, independent of whether 128 or
256 threads participate. Explicit source calls on different matrix slices each
own their supplied MNK. S5 neither splits a tile call into actor events nor
divides its work by actor count. `tests/test_frontend_gemm_work.py` checks thread
count invariance, independent sliced calls and temporal multiplicity, alongside
the per-warp MMA tests. Any later event partition requires its own execution
semantics; the old analyzer's 128-thread split is not an S5 input fact.

`profiles.py` prepares each operation/metric formula once from effective model
guards and its own context domains. Source guards remain audit-only. Parallel
tile domains do not multiply by CTA size; independent Vectorized loops remain
per-thread work, as recorded by the retained loop `source_kind`. A tile declared inside a proved
thread group retains that entry evidence; later mixed thread/logical restrictions
without a coordinate map remain local gaps. Vector effect masks currently need
a lane-count rule. A temporal domain depending on spatial coordinates may have
a valid total while its per-round view remains unresolved.

`integrate.py` consumes prepared expressions and domains only. It uses constant,
low-degree polynomial and linear guard interval sums, then bounded coordinate
substitution. It never calls the value resolver or expands operation graphs.
Numerical power sums use Python integers to avoid intermediate int64 overflow;
unsupported symbolic integer ranges retain a local gap. Budgets and timings are
reported separately for preparation and integration.

Profiles retain the integrand, context revision, count domains, per-axis views,
total, active-round count and full-domain mean denominator. Empty domains have
no mean; unknown/nonempty conditions remain explicit. `integrate_profile(...)`
restricts the original domain and formula, so nonuniform thread slices are not
allocated by population ratio. S6 dependency parsing and S7 backend assembly are
not implemented by S5, and a generated work report does not imply latency.

WS integer arithmetic currently retains raw quantities. The older policy for
omitting proved control-only WS instruction cost has not been migrated into
this experimental S5; no general integer/WS zero-cost assumption is made.

### Call effects used by S3

The experimental S1 adapter registers the pinned scalar `tl.fast_rcp`,
`tl.ieee_fdiv`, CUDA `__fdividef`, and packed `tl.min2/max2` signatures as
value-only computations. Their operands retain numerical provenance; these
calls do not create writes to exposed allocations. Unverified signatures and
other external symbols retain unknown semantics.

`tl.ptx_cp_async(dst, src, count[, predicate])` writes only its destination and
may read its source. `transfer` records the argument positions, logical-element
count unit, optional source predicate, zero-fill action when that predicate is
false, and asynchronous group completion. The predicate does not suppress the
destination write, and recognizing the transfer does not prove completion or
make its result statically readable. `tl.atomic_max_elem_op(dst, value[, order])`
has a read/write effect on its destination and a separate value operand; it does
not invalidate unrelated storage. Argument expressions are still evaluated.

These descriptions are consumed by S3's existing definition/effect machinery,
not by a legacy parser. S5 numerical, transfer and scalar atomic-max quantities
are registered separately above. Source
attribution alone does not imply a completed work profile. Shared value tracing
and finite-loop exit queries use the common query layer described below.

Additional pinned call contracts cover `tl.ieee_add/mul`, packed `tl.abs2/mul2`,
the scalar `tl.rng_init/rng_rand/rng_rand_float` forms, and `tl.warp_reduce_max`.
RNG operations carry an `implicit_state` description (per-thread curand state,
initialization or sampling, write or read/write); they do not invalidate IR
buffers and are not pure arithmetic. S3 leaves sample values unresolved while
recording their numerical origin, without executing the generator. The state
description preserves the need to bind samples to the lowering-selected
initialization; this is not a completed dependency graph or a simulation.

Warp max is a synchronous collective whose value input is argument 0 and whose
result is distributed to warp lanes. It remains non-static. Its `collective`
description distinguishes it from shuffle operations; S5 consumes it using the
explicit hardware-collective approximation above. Semantic registration alone
does not invent pricing. The existing RNG counting rules can consume the
registered random operations.

## Shared query redesign

The common-source implementation now lives in `frontend/queries/`. The public
`Query` facade and operation contracts remain compatible. `attribution.py` is
the provenance projection over common source nodes; `publication.py` and
`input_values.py` are import adapters, not alternative implementations.

The experimental path already shared `Query` across S3, S4 and S5. The missing
abstraction was a common source-resolution graph: value queries, attribution and
publication queries performed overlapping definition traversal. Moving files or
adding a facade alone could not resolve that inconsistency. The legacy
`semantics/expression_query.py` remains isolated from this redesign.

### Ownership and query sessions

The context builder owns definitions, expression evaluation locations, branch
joins, loop entry/backedges/exits and publication evidence. Query sessions read
these products; they neither traverse raw statements to reconstruct a program
nor choose branches, representative coordinates or workload approximations.

A session binds one source/model definition view and a sealed snapshot revision.
S3 may use a construction session against a completed prefix of that graph.
Unsealed backedges must be returned as pending, not mistaken for absent writes.
Closing backedges invalidates construction results through a builder epoch; a
sealed session must not inherit incomplete construction caches. S4 model changes
produce a new snapshot/session. This replaces scattered manual cache clearing.

Requests contain expression/access reference, evaluation context, assumption
context, explicit coordinate bindings and requested result form. The expression's
recorded evaluation context fixes its reaching definitions. The assumption
context adds valid facts/bindings without silently changing that evaluation
location. A model view supplies its own mapped evaluation contexts. Caller/stage
labels are reporting metadata and must not change exact-query semantics.

### Scoped evidence and element-local joins

Arithmetic conditions retain their production context through structural
inheritance. Query-private contexts distinguish source/model revisions,
coordinate bindings, guards, condition origins and modeling assumptions.
Session caches also distinguish the requested purpose and restricted structural
projection; equal exact values need not share a cached Python object.

Writer contexts admit only applicable coordinates and stable arithmetic facts.
Shared source candidates and published writers do not inherit the reader's
physical-thread or logical-element bindings. Explicit writer bindings supplied
by a publication or loop source edge remain usable, including the last-iteration
binding of a finite loop exit. Raw memory predicates are not copied backwards
as assertions about another definition version. S4 representative queries bind
their request rather than rewriting every definition context.

`queries/projection.py` projects a read through disjoint stores and closed
guarded joins. It preserves the source graph and records per-path exclusion
proofs. Every possible arm must reach the same source and instance before the
join can be forwarded; opposite path predicates do not become simultaneous
arithmetic constraints. Value, attribution and publication reachability use
this common projection. An unsuccessful projection retains candidates and does
not disable existing same-actor or protocol-witness resolution.

Open shared-writing branches with retained alternative arms retain
interference-scope references. A selected single arm has no sibling writer in
the selected model and must not acquire this obligation. A read in
one thread arm cannot revive an old snapshot while a sibling actor may overwrite
it. This implementation refines closed joins; open sibling branches remain
locally unresolved unless existing independent evidence handles the query.
Restricted address projection cannot recursively invoke publication evaluation.
Cycles, incomplete definitions and budget exhaustion are not evidence of an
absent write. No cross-revision publication cache or runtime loop simulation is
introduced.

Completed subproblems, including pending construction facts, can be reused by
sibling paths within a single value request. This request-local memo is discarded
after the query; pending facts do not enter the longer-lived session result cache.
Thus an unsealed diamond graph is visited linearly without treating an incomplete
backedge as a permanent answer. Query-specific publication snapshots admit only
applicable round/CTA bindings when evaluating writer guards; writer lanes still
come from the publication's own enumeration.

Selected-model values retain their assumption origins through constant, bind,
equal-value joins and publication projection. Both `assumed` and `modeled`
inputs remain nonexact after a join; they are not promoted to source-exact facts. Source
contexts, ordinary/WS selection policy, S5 work profiles and S6/S7 interfaces
remain unchanged. Nonfirst-round shared-publication support and S4's global
selection/rebuild organization remain deferred.

### Result contract

The internal source graph uses immutable `SourceNode` and `SourceEdge` records,
memoized by a query session and shared between value and provenance queries. It
contains definition alternatives/edges, rather than a flat list:

- definition reference, RHS/access reference and writer context;
- element/region coverage evidence, including disjoint and unresolved overlap;
- path predicate references, their polarity, evaluation context and definition
  version (not just equivalent printed expressions);
- reader-to-writer coordinate bindings and storage-instance identity;
- visibility/order evidence or the missing proof;
- loop entry, carried/backedge and exit relationships;
- explicit unknown-effect, uninitialized, incomplete-graph and budget terminals.

Edges distinguish payload, address selection, control selection, protocol and
loop-carried relationships. An index used to select numerical data is not
automatically a coordinate-valued payload. Conversely, a stored coordinate does
not become numerical data just because it was read through memory.

Value results retain exact constants, exact symbolic expressions, conditional
expressions where representable, bounds, and partial/unresolved results.
Provenance results retain data, value-coordinate, address-coordinate and control
origins separately. Source completeness, visibility, coverage, value precision
and bounds precision are independent fields. A missing exact value must not
erase known source facts. Distinct input loads must not become the same value
merely because their numeric intervals coincide.

Source queries establish element coverage before demanding writer visibility.
A store proved disjoint from the requested element emits only its `prior` edge;
no actor or publication proof is needed for that store. The predecessor still
has to satisfy the normal coverage/visibility contract. Exact or possibly
intersecting stores retain all existing visibility checks. This applies to
both value and attribution projections, in every consuming pass; it is not an
S4 shortcut or a rule keyed by storage/kernel names.

The first integration keeps the published operation fields (`resolved_value`,
`address`, `definition_refs`, `attribution`) stable via explicit adapters. An
optional immutable evidence reference may be added for reports; it must not
become a second competing identity or a new downstream admission gate.

### Source resolution rules

1. Normalize the requested access using storage/view identity, element offset,
   strides, dtype and coordinates. Private memory includes the owner thread in
   its instance identity; shared memory includes its CTA, and remote cluster
   accesses retain the peer identity. These affect aliasing/visibility, not
   whether a storage class is eligible for tracing. Unsupported view mappings
   remain unresolved; layout equality alone never aliases distinct allocations.
2. Start from the definition at the read's evaluation context. An ordinary store
   that definitely misses the requested region is skipped. A definitely covering
   visible store supersedes earlier ordered writes for that region. Possible or
   partial overlap retains the old and new sources with their conditions and
   uncovered region; it is not treated as unconditional replacement.
3. A same-thread preceding write is order evidence, not proof that no other
   thread can overwrite the element. Competing shared writers must be ruled out
   or represented. Source-tree order alone is not cross-thread visibility.
4. A branch join selects only alternatives proved under the request's versioned
   context. Otherwise it retains guarded alternatives. Equal values may collapse
   after coverage/visibility is established; unresolved races are not legalized
   by coincidentally equal RHS values.
5. A call effect uses its described read/write region. Non-overlapping effects
   are skipped; unknown potentially overlapping effects remain terminals. Async
   submission is not completion. RNG implicit state is not an arbitrary write
   to every IR buffer. Values returned by atomics are not substituted by either
   the update operand or the post-update value.
6. Publication resolution supplies candidate writers, their own contexts/bindings
   and synchronization evidence. It does not separately evaluate RHS values.
   A write to a disjoint element must not invalidate an entire prior published
   allocation. A later overlapping/unresolved write cannot revive stale evidence.
7. Loop edges stay explicit. Zero trips select entry state. A proved nonempty
   finite loop with an unconditional covering last write and no early exit can
   evaluate that write at the last coordinate. A nonzero lower bound is included.
   Existing affine scalar recurrence support becomes another explicit rule.
   Conditional writes, unknown termination and more general recurrences remain
   represented until an applicable rule proves their result.

This does not authorize operation-graph expansion or arbitrary execution of a
kernel. Publication's existing bounded coordinate projection must retain its
coverage, competing-writer and resource-budget checks. New general prefix-scan,
binary-search or data-dependent while-loop evaluation is not implied by the
source graph and requires separate rules and tests.

### Consumer boundaries and module organization

Implementation modules (the provenance projection retains its existing import):

| Module | Responsibility |
| --- | --- |
| `contracts.py`, `session.py` | Request/result contracts, snapshot identity, budgets and caches |
| `access.py`, `sources.py` | Storage instances, regions, shared definition/source traversal |
| `queries/evaluate.py`, `attribution.py` | Different result projections over the same source graph |
| `conditions.py` | Context-aware Boolean alias expansion and exact predicate facts |
| `loops.py`, `publication.py`, `inputs.py` | Focused source/value rules; no pass policy |

S3 fills operation/context facts through the facade. S4 consumes exact predicate
factors and provenance, then applies its own representative-path policy. In
particular, expanding `take = live and numeric_test` does not select either
factor. Positive disjunctions cannot be intersected as required conditions.
S5 prepares formulas from existing facts and queries missing values through the
same facade; its integrator continues to consume frozen formulas only. Future
dependency passes can request origins/regions without requiring scalar values.
The query layer never generates workload assumptions or scheduler edges.

Query recursion is a memoized graph walk with explicit loop/backedge nodes, not
recursive replay of every path. Provenance traverses shared nodes once per
compatible query and retains cycle relationships. Value evaluation uses approved
loop summaries or returns a recurrence; it does not assume an initial value to
break a cycle. Budgets distinguish definitions visited, address/coordinate
projections and expression work. Exhaustion is reported separately from a
semantic gap. Caches include snapshot/view, evaluation and assumption contexts,
bindings, access/result form; incomplete and budget-truncated results cannot be
reused as proofs.

### Gap coverage and acceptance

| Existing evidence | Expected coverage / acceptance |
| --- | --- |
| `local a[0]=7; a[1]=9; read a[0]` | Skip disjoint store and return 7; value and attribution cite the same source |
| Single-thread shared write/read | Return the visible RHS through the same evaluator, without requiring a publication |
| Writer thread 0, other readers after sync | Use writer bindings and publication proof; do not substitute consumer tx into RHS |
| Competing writers, missing/conditional sync, dirty published data | Preserve explicit missing visibility/coverage; never invent a value |
| MaxPool1D selected-model `nan_idx = base+kw` | Last-write rule gives the final coordinate; zero-trip, guarded and early-exit variants must remain distinct |
| MaxPool2D Boolean `take` alias | Public condition query exposes factors; S4 separately retains live domain and selects numerical branch |
| Grouped/MoE/Varlen shared cumulative boundaries | Remove direct read/store and disjoint-overwrite blockers; general cumulative recurrence remains a separate obligation |
| CausalConv `start/end` updated by while loops | Preserve exact definitions and exit relationships; no claim that the finite-for rule solves binary search or changing termination |
| TopP/TopK cumulative state and atomic positions | Separate payload/selector origins and precise effects; do not turn atomic return values into constants |
| RoPE supplied position table, nested guards | Retain bounds, expression location and physical/logical-domain separation |
| Existing opaque-call fixture | Distinguish a declared allocation from an unresolved bare pointer; fix fixture/contract explicitly, never hide failure by dropping unknown writes |

Implementation order: (1) source/result contracts and common store/branch/effect
traversal with minimal counterexamples; (2) integrate both value and provenance
and publication evidence, retiring duplicate source selection; (3) migrate loop,
input-range and condition-alias rules; (4) switch S3/S4/S5 consumers and remove
compatibility traversal. Each step runs affected semantic tests. Before accepting
the full replacement, compare all examples and both pinned catalogs under their
existing deferred-case policy. Compare actual conditions, thread domains, values,
origins and work quantities, not just diagnostic totals. Report ordinary and WS
results separately; do not change WS branch-selection/protocol policy as part of
this refactor. Broad timing/latency coverage is outside experimental S1-S5.

### Implementation and verification boundaries

Source nodes retain guarded alternatives, preceding versions, publication
writers and loop edges. Value queries and provenance use the same element-match,
coverage and branch/loop selection rules. Published writer evaluation uses the
common evaluator with writer bindings; consumer thread assumptions are not
transferred into a different writer's context. Same-actor value queries can
inherit versioned path facts without changing the expression's evaluation site.

Shared direct reads and affine recurrence summaries require ordering/visibility
evidence, not a storage-class admission switch. A singleton thread writer must
also rule out preceding competing writers. A reader's thread condition cannot
remove writers in sibling thread arms. Disjoint ordinary writes can preserve a
previous publication for the queried element; overlapping, uncertain and
conditionally published cases remain unresolved.

Source selection and memory-value projection are both memoized. This matters
for a chain of conditional joins: a graph with a linear number of definitions
must not be replayed as exponentially many paths. Equivalent assumption views
are canonicalized and writer-context views are cached within the query epoch.
The context builder invalidates construction caches when sealing loop backedges
and again before materializing final operation facts.

`tests/test_frontend_queries.py` covers disjoint stores in local/shared memory,
same-thread visibility, competing actors (including equal RHS values), partial
publication invalidation, last-write and affine loop summaries, zero iterations,
conditional updates, Boolean aliases, evaluation-site preservation and join-DAG
query cost. Existing publication, S3, S4 and S5 tests remain part of acceptance.

Two old fixture expectations were corrected explicitly: an opaque pointer test
now declares the separate allocation, while an undeclared pointer still has a
negative test; `x=100; x=x+1` inside a finite loop can now yield 101 through the
last-write rule, while two increments remain outside that simple recurrence
rule. Neither change permits arbitrary runtime execution.

General cumulative memory recurrences, data-dependent while termination and
atomic return values remain explicit gaps. A common source graph provides their
inputs and boundaries; it does not substitute a simulation for missing rules.

Ordinary S4 value-role classification uses a separate payload projection at
shared publication boundaries. A published shuffle result keeps its selector
and control origins in full attribution, but these origins must not be copied
into the writer's numerical payload. The payload projection follows the same
publication writers and binding evidence, projecting their payloads instead
of their full origins. This does not change numerical value resolution or WS
selection policy. A regression checks that the selector remains in full
attribution while a mixed thread-range/data predicate retains only its actual
thread range for workload counting. Stored coordinate values continue to have
coordinate provenance, as covered by the existing publication tests.

S5 formula integration normalizes scalar Boolean bitwise AND/OR/XOR/NOT into
logical expressions before simplification. The pinned analyzer otherwise can
leave even `bitwise_and(True, True)` unevaluated. This is formula evaluation,
not branch selection: unknown conditions stay symbolic, and integer bitwise
operations and vector masks retain their original semantics. Regression counts
cover a 96-element tail over two 64-element rounds, its symbolic per-round
formula, independent row multiplicity and Boolean alternatives.

Pinned external/instruction registrations keep three distinct responsibilities:

- `tileops::w4a16_dequant_word` is a value-only call with four typed arguments.
  S1 adds no memory write. S5 counts each source invocation as two integer
  operations (shift and LUT), two half subtraction lanes and one lane selection.
  This policy does not assume cross-call compiler CSE or constant-selection
  elimination. Final cost decomposition consumes these closed amounts into
  integer, half arithmetic and selection primitives, preserving the original
  operation's dependency endpoints.
- WGMMA descriptor initialization writes its destination descriptor register;
  offset adjustment reads and writes that register, with offsets in bytes.
  The encoded shared pointer is a locator, not a shared read. These operations
  preserve descriptor metadata for downstream consumers and contribute only
  dependencies under the address/control cost policy.
- `tl.pack_b16` preserves two half bit patterns in one uint32 value and follows
  the bit-reinterpretation cost policy. It does not write arbitrary storage.

This registration does not by itself resolve the memory tiles encoded by a
descriptor, nor implement TMA/WGMMA completion protocols. Those consumers must
use the descriptor's origin and update chain, not treat it as tensor data or
infer completion from an immediate descriptor update.

`tl.tileop.im2col` follows the pinned CUDA `Im2Col::Lower` contract. S1 records
global-source/shared-destination effects, address transformation and whether
the caller supplies a completion barrier. Without that annotation, lowering's
internal barrier/wait makes the tile operation synchronous. With it, S6 reuses
the TMA transaction ledger, including the barrier slot and optional
`emit_arrive`; registration never invents a completed generation.

S5 counts one tile invocation using the destination's final two extents, for
both read and write bytes. It does not count the entire source image or multiply
by the issuer thread count. `im2col/full_destination_tile_bytes/v1` counts the
full destination tile even at padded boundaries. The dependency source region
remains conservative; it is not a contiguous cache-access description. Final
binding consumes the closed byte count with TMA cost and explicitly reports
`transformed_address_cache_reuse_not_modeled` / `bytes_only_assume_miss` rather
than inventing rectangular source-cache reuse.

Low-level persistent-kernel memory contracts:

- `create_tma_descriptor` has `7 + 4*rank` arguments; the global pointer is
  argument 2, not the type code at argument 0. S1 records the descriptor schema
  and S3 retains the global storage identity, fastest-first shapes, byte
  strides, box sizes, element strides and encoded element type. Constructing a
  descriptor has no tensor memory effect. Unsupported descriptor layouts remain
  local address-consumer requirements.
- `tma_load` reads that global storage and writes the explicit shared pointer.
  S5 counts the descriptor box per issuer using its encoded element width.
  S6 independently obtains transaction bytes from the same frozen geometry and
  binds argument 1 as the barrier. It invents neither an arrival nor a commit:
  explicit `expect_tx`/arrive operations remain separate protocol inputs.
  Source coordinates remain operands; a descriptor box alone does not establish
  a rectangular source-cache mapping. Nonunit element strides, packed U4/U6 geometry and 2-CTA completion
  are not silently modeled as ordinary scalar formats / single-CTA completion.
- `ptx_stmatrix` m8n8 x1/x2/x4 writes only its shared destination and reads its
  packed register values through ordinary operand dependencies. S5 counts
  `128 * matrix_count` bytes per complete warp, once, and reports an incomplete
  issuer-domain requirement when that count cannot be established. S7 consumes
  those bytes as a shared store. It is not an asynchronous commit or CTA barrier.
- `tl_shuffle_elect` has no memory effects and is dependency-only work. Its
  predicate selects one active lane in each eligible warp; the lane identity is
  unspecified. S3 retains that fact with implicit physical-thread provenance.
  The `thread_election_refs` value-origin evidence prevents S4's unresolved-data
  fallback from replacing election with an always-true first branch, including
  through aliases. Address/control provenance alone does not turn a subsequent
  numerical payload into an election result. Concrete membership/protocol actor
  binding remains unresolved until a consumer has sufficient election evidence.

### Loop-domain publication after definition closure

S3 builds loop headers before their carried definitions. A nested loop can
therefore initially have a `loop_backedge_pending` bound. After closing the
definition graph, S3 re-queries unresolved lower bounds and extents in structural
preorder, using each loop's entry context, and publishes the result to every
context carrying that axis. Domain-dependent query caches are invalidated before
operand/participant facts are materialized. S4 context rebuilding uses the same
finalization; S5 and S6 consume the resulting axis facts.

This step does not expand loops, choose a representative iteration, replace a
modeled count, or simulate a runtime recurrence. For example, a proved additive
recurrence can supply `outer + 1` as a nested extent. A runtime-derived recurrence
remains unresolved, with its final query reason rather than a construction-time
pending reason. Source contexts remain immutable across S4 model revisions.

### Explicit TMA store instruction contracts

The non-reduction form of `tl.tma_store` reads its shared source and writes the
global tensor-map target. S5 uses the same descriptor-box byte rule as TMA load,
per issuing invocation; source allocation size does not determine transfer size.
`tma_store_arrive` commits the issuing actor's open store group. It neither
modifies tensor data nor completes that group. `tma_store_wait` retains its count
and exports `source_read` completion for the default/read form, or
`full_transfer` completion when `read=False`. No implicit commit is invented.

These S1/S3/S5 facts are usable independently of S6 queue closure. Until S6 can
consume the appropriate completion frontier, the store-group requirement stays
local to that protocol consumer. In particular, a source-read wait must not be
used as evidence that the global destination is ready. Reduction-store forms
remain unregistered rather than being treated as ordinary copies.

S6 WS now consumes explicit bulk-store commits with two compact retirement
frontiers. `relations` contains whole-transfer completion witnesses;
`read_completions` contains source-read witnesses with their original operation,
inner coordinates and issuer queue. A read wait advances only the latter.
A subsequent full wait must still account for pending global writes. Both
frontiers reuse the existing ordinal solver without expanding task iterations.

A wider wait domain joins each covered issuer's queue independently. It does
not pool their submitted groups. Bulk commit/wait controls are partitioned by
the existing actor cells in the execution graph, so a completion edge to one
issuer cannot become a rendezvous for other waiting threads. Unknown partial
coverage remains a local queue ownership requirement.

Barrier normalization and queue occurrence analysis share the exact-actor
membership rule: a stable symbolic full-mask election is sufficient; a concrete
lane number is not required. Activation guards and joint predicates remain
independent proof obligations, and candidate bounds alone are insufficient.

Read-only witnesses are not passed to the ordinary `async_wait_complete`
publication consumer. For scheduling, S6 maps `source_read_done` to the existing
copy's `done`, recording `source_read_uses_whole_transfer_done`. This is an
explicit conservative timing approximation: it adds no operation or workload,
and uses the full transfer duration to bound source reuse. The original queue
witness remains read-only; it cannot prove destination publication or retire
pending global writes. Full transfer waits use the same common graph path.
This timing projection is separate from S3 metadata visibility.

### Low-level WGMMA and descriptor provenance

S1 registers the pinned SS/RS argument schemas separately from tile GEMM.
Instruction shape/precision, register-versus-descriptor operands, accumulator
scale and explicit group submission are semantic facts. Only the accumulator
is written; a literal zero accumulator scale removes its input read.

S3 follows local descriptor initialization/offset definitions without evaluating
encoded descriptor bits. The operand address retains both the descriptor cell
and the shared payload, definition provenance, layout parameters and byte
displacement (descriptor instruction offsets use 16-byte units; descriptor
advance uses bytes). S6 emits separate reads for descriptor state and payload.
An unproved swizzled footprint is explicitly storage-conservative, not an exact
scalar address or a reason to discard its storage identity. Unsupported
descriptor sources stay local address facts; they do not turn the instruction
into a write to unrelated metadata. Register fragment offsets remain in their
allocation's element units.

S5 counts `2*M*N*K` per complete, aligned 128-thread warpgroup; it does not
multiply this amount by the lane count. SS reads shared A/B, RS reads register A
and shared B. S7 receives the instruction MNK and closed quantities through the
common GEMM binding. Ordinary and WS S6 queue parsers share the explicit-submit
contract: low-level WGMMA requires a later commit/wait, whereas the existing tile
intrinsic retains its implicit commit. Missing commits remain open obligations.

### Same-thread shared values across branch merges

A shared merge's enclosing context is not the reader's thread domain. For an
element query, the common source resolver can use the reader's branch facts
only after proving that every possibly overlapping reaching writer belongs to
that same singleton thread (or an earlier completed publication). It checks
all alternatives before choosing an arm. A different reader, an unknown
writer, or a competing sibling writer retains the visibility requirement;
provably disjoint writes to another element do not block the query. This rule
is independent of ordinary/WS paths and does not introduce synchronization.

### Persistent carrier versus instruction loops

S6's average-task recognizer selects an inner handoff cycle, not the innermost
loop containing any protocol instruction. A lowering loop containing only
submissions (for example, several WGMMA instructions followed by a commit/wait
in its parent) remains part of its parent's handoff. It cannot disqualify that
parent as the task's pipeline carrier. Existing occurrence checks still reject
slot-selection loops that do not execute repeated handoffs. An unresolved
carrier count remains a count requirement; it must not make the recognizer
silently fall back to an unaveraged task domain.

### Election cardinality and lane identity

S3 records a recognized warp election as `participants.selection`, including
the invocation context, eligible warp cohorts and their selected counts. A
proved count does not make `exact_points` or `exact_membership_when_active`
known: the selected active lane remains unspecified. Eligibility uses CTA
warp numbering, including the first-warp-only form. This initial proof covers
`threadIdx.x` domains with optional unit y/z launch dimensions.

The incoming cohort is read from the election call's context. The pinned
TileLang/CUTE helper uses mask `0xffffffff`; its proof requires a complete warp
at the call. A partial incoming warp does not establish a valid full-mask
election. A later filter that removes part of an eligible cohort may remove
the winner, so its count also stays unresolved. Data activation remains
separate from count when active.

[PTX elect.sync](https://docs.nvidia.com/cuda/archive/12.3.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync)
specifies deterministic selection for the same membermask. Complete, identical
cohorts at separate helper calls therefore share a symbolic actor identity,
without assigning lane 0. S6's ordinary and WS actor comparison consumes this
identity; positive and negative election arms remain disjoint. Unknown lane
identity alone does not block scalar protocol normalization. Memory publication
still needs its own release/acquire and source-definition evidence.

S5 consumes the proved cardinality for lane-independent scalar invocation
quantities. It removes only the membership predicates covered by that proof,
keeps activation/effect predicates, and integrates the remaining axes. A work
formula or remaining loop bound that needs the unknown lane still has a local
requirement. Tile/collective quantities are not multiplied by this count.
S6 consumers must separately establish any required actor ordering or
publication relation; cardinality alone is not a synchronization proof.

### Explicit mbarrier transaction credits

S6 maps `expect_tx`, `arrive_expect_tx` and TMA submits to the existing barrier
generation ledger. `expect_tx` contributes bytes only; `arrive_expect_tx`
contributes both an arrival and expected bytes. Transfer bytes come from the
frozen completion contract's region and dtype, not S5's averaged workload or a
buffer allocation's size. A lowered load needs an explicit expected-byte
record; the tile-call contract retains its lowering-managed expectation.

Expected and completed byte streams must balance in every generation. Equal
totals across the whole loop do not suffice. The proof partitions finite
generation ranges and periodic residue classes without cloning main-loop
events. Proved inactive inner coordinates are removed before spending the
outer-axis residue proof budget. Unproved geometry, generation mapping or byte balance stays local to
the corresponding protocol requirement and cannot release its waits.

Finite submission-only sections may drain into the next single arrival on the
same issuer and channel. S6 retains their source-coordinate progressions and
inner bindings, associates all occurrences with one generation, and multiplies
the per-submit transaction bytes by that occurrence count. The resulting
paired dependency map broadcasts the target coordinate (`step=0`), as existing
asynchronous completion frontiers do. A batch is not a periodic handoff-loop
coupling. An intervening wait, an arrival inside the section, or a subsequent
arrival loop prevents this finite-batch rule from bypassing the ordinary
generation solver. Structural validation checks paired occurrence counts
separately from generation counts; graph consumers preserve the full map.

### Uniform shuffle value queries

The common query layer may propagate a scalar constant through indexed
`tl.shfl_sync` / `tirx.tvm_warp_shuffle`. It consumes the call's existing
participant fact, requires complete warp cohorts and a full mask, checks the
selector and subgroup width, and proves the payload constant in the call's
context without reader-specific physical-thread bindings. It does not choose
a representative lane or turn unresolved shared memory into a known value.
Partial cohorts, unknown payloads and lane-varying payloads keep their local
query gaps. This projection is independent of S5 cost and S6 dependency rules;
closed shared publication values can flow through it into later loop bounds.

### Capacity-based ordinary loop count model

After exact counts and value-derived finite bounds fail, S4 may model an
ordinary loop using a mandatory unit-stride store's target dimension. The
explicit premise is legal memory accesses: a sequence of distinct consecutive
indices must fit in that dimension. The base may be unknown but must use an
unchanged definition and invariant indices throughout this loop. Both implicit
and explicit contiguous layouts are accepted. Conditional stores, nested loops,
changing bases, modulo indices and non-unit strides do not supply this bound.

The `finite_loop_upper_bound` record names the store, storage/view, dimension,
axis, stride and legal-access premise. Only the model's iteration count changes;
the source extent, atomic results, address values and source loop-exit queries
remain unchanged. WS task averaging is not routed through this ordinary-loop
policy. Such upper-bound counts may overestimate work and are reported as modeled.

### Local arrival order and cross-group handoff extent

S6 keeps the applicability of a synchronous source's completion before its
actor-local arrival separate from the arrival-to-wait handoff domain. A final
arrival can have no future waiter without losing its preceding local effects.
The graph consumes prepared occurrence views, checks common section, lexical
order, actor coverage and synchronous completion, and intersects the actual
source and arrival domains. It records `source_and_arrival_occurrences` as the
proof applicability. Conditional arrival domains remain conditional; unrelated
actors and asynchronous sources cannot use this rule. Queue completion retains
its separate proof. Cross-group protocol maps and generation counts are unchanged.

This fixes the two-round DeltaNet/GLA FP32 periodic-coverage gaps without
enlarging their inputs, expanding the main loop, or weakening the periodic
projection's coverage check. Their S5/S6/S7 requirements are empty in targeted
validation and both reach Program/analyze; full-catalog verification is pending.

### Group-local named synchronization in WS auxiliary loops

WS carrier selection distinguishes cross-role coupling from a named rendezvous
used exclusively by one exact actor. Only when every protocol action of the
candidate loop is a named rendezvous, and every use of each named channel
(including boundary uses) has equivalent participants, is the loop classified
as auxiliary with `local_rendezvous_loops` evidence. Mere participant overlap,
unknown actors/channels, and unmatched arrive-only actions do not qualify.

This is structural classification, not a generation proof. The named-barrier
solver still verifies counts and generations. Auxiliary loops retain their
original loop tree and use the existing common boundary-section composer;
neither their work nor their synchronization is discarded.

The ordinary section solver and WS graph now share proxy-fence issuer and
phase rules. A zero-argument `tl.fence_proxy_async` orders shared accesses for
its issuers only. Prior synchronous work uses completion order; prior async
work uses issue order and keeps its separate completion obligation. The fence
does not publish unrelated actors' writes or act as a CTA rendezvous.

S1 records the existing tile-call family as `semantics.tile_family`. S6 consumes
that fact when partitioning actor-local scalar events: a tile copy, fill,
reduction or GEMM stays one source execution even when its register operands
are local and the participant set intersects several protocol actor cells.
It remains attached to every applicable actor cell. This preserves S5's tile
quantity and prevents duplicated tile work in S7; scalar events may still split
and consume their physical-thread work domains normally.

### CTA rendezvous inside compressed ordinary inner loops

An unconditional, exact full-CTA `storage_sync("shared")` remains a synchronization
boundary in each cap16 representative. Its known activation is distinct from
the absence of an exact inner coordinate. S6 records
`inner_serial_cap16_rendezvous`, preserves ordering in the compressed model,
and leaves S5 total-work allocation unchanged. The ordinary must-write test
still rejects compressed coordinate coverage; this rule does not strengthen it.
Named barriers, async submissions/waits, partial participant domains and unknown
activation do not use this rule and retain their own projection obligations.

### Election execution rendezvous and named-sync fallback

S6 projects the pinned helper's full-mask `elect.sync` into one execution view
per physical warp. Incoming issue order reaches each participating cohort;
its completion orders subsequent operations in that cohort. Elected predicates
retain their symbolic leader identity. No concrete lane is selected, and no
cross-warp election barrier is invented. Source operations and workload facts
stay immutable. This execution rendezvous is not a shared-memory publication
proof and cannot retire asynchronous transfers.

Ordinary named synchronization retains its existing fast admission. If admission
fails, S6 groups eligible exact, unconditional full-warp contributions by the
hardware barrier ID within the Region. A per-warp program-order ledger closes
only a frontier whose credits match the threshold. Distinct source calls may
contribute to the same generation. Closed generations get separate zero-work
arrival views and release constraints; they also provide shared visibility
ordering to the existing memory consumer. Insufficient or excess contributions
remain specific diagnostics with the pending frontier. In particular, excess
contributors are not partitioned by actor or thread number to force closure.
Partial warps and unresolved activation retain their existing diagnostics.
The fallback does not expand the main loop or rewrite S3 participant facts.

### Scoped elected metadata publication

S4 final materialization records `Module.publication_evidence` for the common
value-query service. It reuses the mbarrier normalization and generation ledger
on materialized operation facts, without selecting a main pipeline, constructing
memory dependencies, averaging work or assembling Regions. Queries only consume
the table; they do not mutate source contexts or run S6 recursively.

The explicitly approved `warp_metadata_publication_assumed` approximation lifts
a scalar integer shared store by a known single writer to a subsequent election
and elected arrival in that same complete warp. The mask and symbolic elected
identity remain intact. A closed generation, matching wait, consumer actor,
source/target coordinates, element address and writer version are still required.
Partial warps, missing elections, unmatched channels, pre-wait reads and competing
writers do not gain visibility. Nested source coordinates must be supplied by the
protocol proof. A source call is not equated with a complete generation.

The serialized witness includes its model revision, assumption, source definition,
writer/election/arrival/wait references and generation map. Projected values carry
`certainty=assumed` and the assumption in their origins. Rebuilding S4 clears the
table; query caches are invalidated after evidence and axis facts are refreshed.
Known warp-uniform formulas may retain task coordinates through shuffle; resolving
one reader lane never establishes uniformity. Entry plus previous-iteration
overwrites are summarized only when the update guard covers every subsequent
iteration. This does not execute task bodies or simulate runtime searches.

Resolved S0 value joins use a value-level Select for interval queries, preserving
the source branch tree. Thus finite bounds on either arm remain visible to
protocol overflow checks. The value's assumption provenance survives the join.

S5 integrates only its prepared formulas. When a task-dependent domain prevents
a closed sum, independent thread/element dimensions can still be summed, provided
no remaining domain bound depends on the eliminated coordinate. Substituting a
finite task coordinate then retries closed sums on the remaining formula before
enumerating its points. The same integration budgets remain active throughout;
this does not clone operations, change the pipeline or execute kernel state.
Identical prepared expressions and ordered domains share mathematical results
within one S5 build. Equality includes all bounds and free-variable identities;
operation identities, owners and participation facts are never merged.

The value-query service also distinguishes a scalar last-write from an
injectively indexed fill. For an unconditional `buffer[r] = formula(r)`, it can
map a later element index back to the unique writer coordinate, prove that
coordinate lies in the loop domain and substitute it into the RHS. Conditional
writes, non-injective layouts and out-of-domain reads do not use this summary.

### S4 execution reachability finalization

S4 publishes a consistent selected execution structure after its final evidence
update. `refresh_execution_reachability(module, query, root_active=...)` consumes
context axis extents, branch `selected_edge` and scenario activity. It updates
loop `empty_iteration_domain` and `Operation.active` together. Known model extents
take precedence over source expressions; an unresolved extent is not an empty
domain. Symbolic emptiness requires proof over the enclosing context/domain;
neither a zero representative value nor a zero average establishes it. An empty
loop disables its body, not its entry/header expressions.

The final materialization order is operation facts, publication evidence, axis
facts, execution reachability, then refreshed operation facts and attribution.
Findings and workload variation records consume this finalized state. This step
does not rerun branch selection, rebuild definitions or remove source nodes;
operation IDs, context references and publication witness identities stay stable.
Structural source ordinals include inactive operations and therefore stay stable
when reachability changes; event inventories still filter `Operation.active`.
S5 and S6 consume the published activity and domain facts rather than selecting
execution paths again. Zero-round protocol bodies therefore do not enter S6's
pipeline inventory, and are not replaced by one round or an averaging fallback.

### Additive counters and deferred queue commits

The common value-query service recognizes `x + delta`, `delta + x` and
`x - delta` through the same additive recurrence rule. It retains the existing
element-address, definition and visibility proofs; `delta - x` is not an
additive update. This applies to both loop-header and loop-exit queries.

S6 carries a submit-only finite loop as compact source-coordinate domains until
a later explicit commit. All submissions in those domains belong to that one
group; a following wait closes the group using many-to-one coordinate relations.
If the commit is itself in a repeated section, the carried batch belongs only to
its first occurrence. Subsequent occurrences contain only their own submissions.
No main loop is expanded and no extra commit is synthesized. Bulk source-read
completion remains separate from full-transfer completion. A periodic body that
both commits and leaves a trailing open group still requires a carried-group
recurrence; it is not covered by the submit-only-loop rule.

`tl.warpgroup_arrive` is a WGMMA register issue fence, not a barrier credit,
queue commit or completion witness. S6 registers it separately from operand
compiler fences and shared-memory proxy fences. Within its covered actor domain,
prior synchronous register accesses precede the fence at completion; prior async
operations retain launch order only. Subsequent WGMMA submissions follow the
fence. Finite coordinate domains remain compact across sequential sections.
Async group retirement is still exclusively determined by queue waits.

Finite submission-only loops whose mbarrier effects all have disjoint-actor
boundary wait partners are auxiliary serial loops. Selection retains the
boundary-coupling evidence; it does not certify generations or byte balance.
Unknown loop extents, missing partners, mixed wait/submit loops and unresolved
actor relations do not use this classification.

The generation ledger accepts a singleton phase-one wait against an initialized
slot with no arrivals, transactions or pending effects as generation -1 already
satisfied. Its exit remains generation 0; no credit or dependency is synthesized.
Phase-zero and repeated-generation waits retain their closure requirements.

### Persistent protocol boundary migration

The source-domain audit of v0.1.0 noncausal persistent GQA distinguishes two
remaining gaps. Seven source tasks supply 224 arrivals on kready slot 0. The
dense consumer has one prefix wait plus 223 task-body waits, and its mapping
closes before task averaging. The average-task view retains only 32 arrivals
but still contains the next-task prefetch wait. That relation needs an explicit
task-boundary endpoint; increasing the modeled inner count would be incorrect.

The other consumer has one prefix wait and six next-task waits. Its ordinal is
not the generation ordinal. The source-domain audit also exposes this issue on
its vready boundary wait. Restoring source task coordinates alone does not fix
these sparse waits. The older `semantics/dependencies/sync_generations.py` uses
the paired publication/release cursor, validates parity and cohort coverage,
and checks progress through reciprocal gates. That is the migration reference;
matching parity alone is not sufficient evidence to select a generation.

Implementation boundary for the remaining work:

- S6 protocol normalization retains source task/inner-coordinate domains.
- S6 generation mapping derives a sparse wait's generation from proved paired
  channel progress. The existing dense ordinal rule remains the fast path.
  The result records the anchor, coordinate map, parity proof and lifetime.
- S6 task projection consumes these solved relations and classifies them as
  internal, task-entry or task-exit obligations. It must not rerank waits after
  dropping the task axis or silently discard prefetch waits.
- S5 source totals remain authoritative. Mapping boundary endpoints must retain
  source work ownership; it must not charge a copied witness as another transfer.
- S7 continues to consume common Region entry/exit contracts, with no persistent
  protocol solver or new scheduling path.

The boundary-loop and initial-phase fixes alone do not implement this
migration; the remaining requirements stay visible until these contracts close.

S6's `publication_cursors` query computes
the source-local rank in the merged publication/wait stream minus the wait-only
rank, yielding the number of publications strictly preceding each wait. This
retains finite sections and arithmetic progressions without expanding task
rounds. Source occurrence coordinates and inner bindings remain attached.
For the sparse kready waiter in the source-domain noncausal GQA audit, its
kfree-slot publication cursor is 32, 64, 96, 128, 160, 192 at the six task
boundaries. A cursor by itself is not a generation assignment. Recovery queries
the necessary cursors on demand and records certified generation assignments;
it does not compute an unused all-channel cursor inventory on the dense path.

The generation ledger now consumes these cursors through a reciprocal handshake
proof (`ws/handoff.py`). For ready channel R and release channel F, it requires:

- Both channels have a closed contribution basis, with aligned generation counts.
- Every R publisher waits for F generation g-1 between its publications g-1 and g.
- The sparse waiter contributes to every F generation on its own strand, and
  each of those contributions follows completion of R g. The witness may be
  its own wait, or a solved named rendezvous carrying another actor's completed
  R wait. Another contributor's progress alone is insufficient.

At a sparse wait after p local releases, R p-1 is complete and R p+1 cannot
complete yet. Parity therefore selects between p-1 and p. Source-order cursor
proofs, phase and finite coverage are all retained; matching numbers or parity
alone never pair channels. A full-warp wait may gate an elected publication only
when the existing participant-coverage query proves containment. No elected lane
is assigned. Incompatible candidate channels remain unresolved.

Named generations are solved before this mbarrier consumer. Source-local order
locates the last completed R wait before a named arrival, then the solved named
relation transports that fact to its receiving actor. These transported facts
are proof records, not new instructions or barrier contributions. A later known
completion also rules out selecting an older epoch solely because parity fits.

Dense ordinal mapping remains the first pass. Sparse strands are also checked
when that pass reports success: a single tail wait must not be mistaken for an
already-satisfied initial phase. Certified remapping passes through the normal
ledger again, including transaction completion and lifetime checks.

The source-domain noncausal GQA audit now closes all 12 mbarrier channels: the
second consumer's V tail waits map to 31+32*task, and next-task K waits map to
32+32*task. The latter preserve source task=target task+1. This establishes source
protocol closure, not complete average-task timing. The single-task adapter still
needs to carry those cross-task endpoints into the common boundary contract;
reranking or deleting them in the shortened model is not a valid projection.

Validation for this step: 938 frontend tests pass, including missing reciprocal
gates, missing named handoff, elected-actor containment, stale parity and compact
8192-task cases. All five example configurations retain zero findings and exactly
the previous latency values. The average noncausal task still has two K-wait
requirements (uncovered generation and phase mismatch), so persistent timing is
not accepted yet. A separate unaveraged causal-source probe has 31 normalization
and inventory findings (10 value, 8 slot/phase, 12 overflow, 1 incomplete basis);
this is not a full-path regression result or evidence of causal protocol closure.

The S6 task adapter now retains its original prepared fact view until protocol
projection completes. For a fixed inner domain, a shortened model's uncovered
wait or phase mismatch can consume the original closed channel proof. This is
implemented in `ws/task_protocol.py`, before memory handoff and graph assembly.
It changes neither S5 work profiles nor the S7 input contract.

The source-to-model map has three explicit cases:

- Same-task relations retain their inner coordinates and existing event IDs.
- Forward task relations become serial-body exit-before-next-entry obligations.
- An adjacent future-task prefetch may be folded onto an existing finite-prefix
  event only when its consumer is in the finite suffix. The model records
  `persistent_finite_task_boundary_serialized`; this is a serialized performance
  approximation, not equality of the original task coordinates. Core endpoints,
  missing variants, batched contributions and variable inner domains do not use
  this fallback.

Every modeled wait occurrence must be covered. Original task coordinates,
generation coordinates, the source ledger and the failed unprojected model
channel remain in `task_analysis.protocol_boundary_projection`. A projected
channel's closure is explicitly labeled `source_task_domain`; it does not claim
that the shortened task has the source domain's generation count. Common Regions
reference this evidence and carry the finite-boundary assumption. No event or
workload is duplicated to serve as a witness.

The initial noncausal acceptance run removes both K wait findings and passes
the structural/source audits. It next exposes `ws_output_finite_order_unresolved`
in finite-region assembly. This remains a failed acceptance, not complete timing;
the cycle must be traced to its source relations before changing assembly.

The finite-order audit found a four-edge prefix cycle caused by occurrence
aliasing, not an invalid source handoff: loop-tail round 1 orders loop-head round
2, while the same-round fence/matrix/store chain covers rounds 1 and 2. Export
had assigned one finite event ID to both occurrences of each source domain.
This turned two legal iterations into a cycle after removing their coordinates.

`ws/output_finite.py` now materializes the already selected finite prefix/suffix
occurrences and slices paired relation ranks onto their distinct IDs. It does
not form a Cartesian product, expand the recurring core, or open opaque loop
sections. A core span broadcasting to one finite endpoint remains compact.
Source-domain allocations are sliced with the same coordinates, preserving
their total counts and operation ownership. Finite ordering uses a heap with
the previous source-order tie break; the resulting common Regions remain
sequences. This correction applies to finite export itself, not a kernel-name
or persistent-only branch in S7.

After finite export closes, the source-work ledger exposed two omitted scalar
occurrences: `131 - cta` in K/V TMA address selectors. Their nonzero cost was an
S5 classification gap. The demand audit found two holes. Locators can retain
lazy `tir[x].if_then_else` expressions, which must be classified like `Select`.
Adding those intrinsic names alone did not close this case: an election guard
tainted a guarded-merge definition, and that taint spread back to the address
arithmetic even though it had no numerical use. A semantic `thread_election`
is now treated as a participant selector in this demand walk. Its inputs still
participate in taint analysis; unknown tensor guards and numerical output uses
retain the veto. The rule remains WS-only and integer-only.
This is not a missing-work exemption in S6. Numeric output uses and runtime
data-derived values continue to veto the omission policy; tile transfer and
matrix work are unaffected by this rule.

Regression validation after these corrections: 956 frontend tests pass. All
five example configurations have zero findings/assembly requirements and exactly
unchanged latency. This is directed regression evidence, not a new dual-library
full scan or acceptance of the causal persistent case.

The real noncausal S5 audit confirms all three inspected TMA address subtractions
are now dependency-only with no work profiles. The source operation identities,
execution guards and dependency expressions are retained.

The completed noncausal S7 acceptance attempt still has 193 requirements:
184 `work_actor_partition_axis_missing`, three
`tma_completion_generation_unresolved`, four
`async_uncommitted_at_region_exit`, and two
`async_queue_participation_unresolved`. Source audit errors and S5 findings
are empty. S6 exports 109 Regions, 58,450 events and 415,375 constraints;
its nine requirements are the protocol items above. The actor-partition
requirements arise when assembly attempts to restrict a split event using a
physical axis absent from its frozen S5 profile. Whether that axis was already
covered by tile/logical work must be established before changing allocation;
neither multiplying by thread count nor suppressing the check is a fix.

This attempt takes about 653 seconds in total (S6 about 216 seconds) and stops
before backend analyze. The large finite export and its downstream processing
need separate size/time attribution; the elapsed time is not evidence of
TileSight search cost. Full persistent timing and causal acceptance remain
unfinished.

Follow-up attribution identifies 17 source operations behind the actor-axis
findings. Their S5 profiles use `elected_lane_cardinality`, not logical Parallel
tile aggregation: each election contributes one selected lane with unspecified
identity. S6 actor-cell partitioning had replaced the candidate hull with two
exact execution subsets (31 lanes and one lane). Symbolic selections now retain
one event and their original participant fact while referencing all relevant
issue-order cells. Exact per-thread domains still split normally. S5 formulas
and S7's missing-axis check remain unchanged.

Auxiliary loops carrying protocol actions are also distinguished from pure
auxiliary computation. Their queue/barrier relations have already been solved
across the WS scope; isolated ordinary-loop composition would lose the adjacent
commit/wait state and re-query unprojected conditions. Such sections use the
solved finite-occurrence export, preserving source coordinates and workload
allocation. Pure auxiliary loops retain common loop selection. Scope protocol
requirements still prevent export; this routing does not discard an unclosed
obligation or alter the periodic core.

Regression after these changes: 957 frontend tests pass; all five example
configurations retain exactly their previous latency with no requirements.
Two additional S6-to-S7 allocation tests verify both elected (one lane) and
non-elected (31 lane) cardinalities without inventing exact lane identities;
the focused workload/export set passes all 21 tests.

The directed noncausal S6 rerun completes in about 269 seconds total, with no
requirements, no deferred WS, and no source-audit errors. All 17 previously
failing source-work samples now bind successfully. It exports 91 Regions,
60,491 events and 417,090 constraints; the original nine peripheral protocol
requirements are absent. This is S6 plus targeted binding evidence, not yet
complete Program/analyze acceptance.

Full noncausal assembly subsequently closes with zero S7 requirements and
enters the existing `analyze_table`/TileSight Program path. Thus all 193 previous
requirements are resolved, not merely hidden by stopping at S6. The detached
draft and closed table both pass their contract validators. One generic draft
validator was reusing a linear operation-list search for every dependency even
though it already had an ID-to-ordinal map; it now uses that map without
changing validation semantics. Replay validates the saved real draft in about
0.16 seconds (loading separately about 4.6 seconds); 19 table/projection tests
pass in the configured backend environment.

Timing is not yet accepted. The main periodic region contains 17,565 operations
and 373,622 constraints, with 61 recurring rounds inside the common seven-task
serial loop. A runtime stack sample places ongoing analyze work in TileSight's
periodic difference-constraint lower-bound calculation. This is evidence of
the current location, not proof that the frontend graph is minimal/correct or
that the backend is defective. Preserve the Program input and audit graph size
and projection before changing any scheduling options or window offsets.
The directed analyze attempt was stopped after approximately 430 seconds in
the backend without a result. This is a bounded observation, not a reported
latency, successful timing acceptance, or proven scheduling infeasibility.
The saved draft, closed table, stack and separate backend-observation record
remain outside the repository for replay. The preceding successful frontend
checkpoint must not be mistaken for completion of analyze.


## S4 deadline and coarse serial fallback

The experimental `analyze_s4`, `analyze_s5` and `analyze_s6` APIs accept
`s4_timeout_seconds=None`. A positive finite value runs ordinary S4 in an
isolated worker. Only elapsed S4 selection/binding time triggers fallback;
startup, serialization failures and ordinary exceptions do not. `None`
preserves the ordinary in-process route. This parameter does not configure the
legacy P1-P3 `staged` API.

`tools/frontend_s3_scan.py --s4-timeout-seconds 120` exposes the same option.
Its outer `--timeout` must leave time for capture/S3, fallback and analyze;
it remains a separate whole-worker deadline. The worker lease terminates S4
if its owner exits, including an outer scan timeout.

Fallback starts from the retained S3 source, discarding the unfinished S4 view.
It retains the first arm of every structural branch (including expression
branches), ignores predicates for work participation, and uses all declared CTA
threads. Predicate calls with writes/protocol effects remain operations. Source
conditions remain provenance, not constraints on this approximate execution.

Loop bounds and work parameters use the first legal enclosing coordinates.
Temporal loop counts remain serial loops; logical element domains contribute
through S5 only. Known zero loops are empty. While loops with a known-false initial condition are empty; other conditional
while loops use the existing explicit two-round model. Unknown unbounded counts/cost rules remain
requirements; no runtime search or atomic-state simulation is added. Values and
address geometry come from original syntax and lexical bindings, never from the
source model's other selected arm. Known intrinsic transfer predicates retain
their separate zero-fill/read semantics.

S5 reuses the operation work rules and integration machinery, bypassing ordinary
control/condition inference. Tile and warp work keep their invocation basis;
full-thread counting does not multiply a tile GEMM a second time. S6 emits only
common serial Regions and done-to-start ordering, without alias, queue or WS
protocol solving. Common S7 assembly remains responsible for cost components and
the detached ProgramTable. The scan automatically selects `event_timeline` for
fallback; normal cases retain the requested backend. Low-level callers must load
the event-provider checkout after choosing the backend for the completed model,
as the existing backend loader cannot mix two TileSight revisions in one process.

Reports include `analysis_mode=s4_timeout_coarse_serial/v1`, trigger, S4 limit,
elapsed S4 time and approximation policies, even with `details=False`. Program
assumptions carry the same policy. Report coarse latency separately from normal
analysis coverage: it does not mean ordinary S4 analysis has been repaired.
This estimate is not a guaranteed upper or lower bound: first-arm selection and
first-iteration quantities can change total work in either direction.
