# Recursive WS Consumption

Status: independently reviewed; real inventory and bounded WS wiring approved.
Predecessor: `recursive-ordinary-consumption-plan.md`.

## Objective

Extend the same interpreted-tree consumer to GEMM/GQA's role-partitioned
execution and existing barrier consumers. Do not implement a second WS visitor,
new dependency inference or a replacement TileSight scheduler.

The current ordinary vertical path preserves exact product and event identity.
It does not yet constitute the public cutover. This slice must preserve those
identities while supplying the existing normalization and protocol contracts.

## Role and execution structure

`EventCollector.finish` removes the temporary `(actor, product)` pair.
Consequently an original `Op.actor is None` does not imply ordinary execution.
Recover participation from the exact invocation event and interpreted domain,
not from an empty actor field, display name or source-order heuristic.

Use the original physical x-thread binding and its selected interval.
Distinguish full participation from a static role subinterval. Non-interval
participation remains explicitly unconsumed until its existing representation
has a target consumer; do not guess a contiguous role.

Preserve role-local sequence, pre-loop work, temporal loop and post-loop work
from the interpreted tree. Forward `(role_interval, live_product)` and
`(role_interval, LoopN)` to existing normalization. `_tag` supplies canonical
role names. A loop with inconsistent child roles is not silently assigned one
role or emitted as an ordinary serial sequence.

Retain the agreed boundary: at most one temporal loop per role, with equal
normalized iteration counts across roles. Treat the role branch as concurrent
execution structure, not as a complete-then-complete sequence between roles.

## Product and loop identity

Ordinary aggregation records certify elimination of counted element axes.
They are not the admission contract for every GEMM, TMA or protocol operation.
Keep temporal tile products using the existing vocabulary contracts, then
assign each dependency/effect obligation to its actual downstream consumer.
Do not globally suppress ordinary gaps merely because the kernel is WS.

Create exact `SourceLoop`/`LoopOccurrence` records at neutral-loop construction.
Preserve starts, extents and compiler annotations. Reuse the existing
normalizer's reroll records with original product keys and retained/removed
identities. Neither a merged loop name nor an operation's final window offset
can replace the source-to-target correspondence.

## Synchronization and effects

Keep zero-product mbarrier wait/arrival and fence events in original order,
including declarations and complete effects. They are pending protocol
obligations, not no-work structural events. Pass the same collected SourceInput
to the existing queue interpretation; never replay source statements.

Reuse `protocols.supplement` and `project_barriers` for generation, transaction,
queue completion and finite-domain flip consumption. Reconcile the final
coverage by exact `(event_id, effect_index)` identity.

Named-barrier marker products already emitted by the vocabulary retain their
exact live bindings. Continue using `_pair_barriers` and its actual target
verification in this slice. Mbarrier migration does not justify deleting the
independent named-barrier path or emitting its markers twice.

## Validation and retirement

1. Inspect real GEMM/GQA inventory before edits: invocation keys, selected role
   domains, source loops, pre-loop events and all zero-product effects.
2. Implement these contracts in the shared recursive consumer. Reuse existing
   normalization; do not introduce source-text or product-name joins.
3. Verify exact normalization/reroll mappings and complete effect coverage.
   Keep any unresolved obligations visible before analysis.
4. Compare GEMM/GQA work, memory accesses, environment, barrier lifecycle,
   consumed dependencies, latency and all report formats against the reference.
   Re-run GELU/Sum to detect ordinary-path regressions.
5. Independently review the implementation and commit the bounded result.

The full public replacement additionally needs ordinary conditional consumption,
definition ownership/materialization and multi-round physical-access coverage.
These must either have actual consumers or explicit local diagnostic treatment.
This plan does not authorize retaining two selectable production parsers.
After a separate cutover review, remove the old statement walk, state replay
and duplicated element traversal together, and run the frozen catalog.

## Read-only inventory

Native recursive collection confirms that all original products have an empty
`actor` field, despite their distinct invocation participation:

| Example | Product-bearing thread intervals | Products/events | Temporal loops |
| --- | --- | --- | --- |
| GEMM | `[0,128)`, `[128,256)` | 6 / 53 | Each starts at 0 with extent 128 |
| GQA | `[256,288)`, `[0,128)`, `[128,256)` | 65 / 167 | Producer starts at 0 with extent 64; both consumers start at 1 with extent 63 |

GQA's consumer startup is outside the counted loop. Equal rounds must be
checked after the existing normalization/reroll; rejecting the raw 64/63
counts would recreate an obsolete entry blocker.

GEMM has eight zero-product effect-bearing events and two barrier declarations.
GQA has 34 zero-product effect-bearing events and five barrier declarations,
including one wider `[256,384)` resource-control invocation. Do not infer the
copy issuer's interval from that separate resource-control event.

Both retain layout-registration and barrier-initialization deferred markers.
The existing declaration/protocol consumer must account for these; intake
alone does not remove them. GQA additionally contains named-barrier marker
products, which must survive normalization alongside zero-product mbarrier
events.

## Role-local aggregation implementation

The ordinary aggregation primitive now accepts an explicit interpreted role
domain. Leaf, outer element scope and role must agree on all non-element axes,
effective ranges, selector bindings and predicates. The event and every access
must retain the same physical thread variable, actual interval and predicates.
Equal thread counts are not sufficient. Empty execution domains are not work.
Declared launch dimensions and the original operation workload remain unchanged.

`aggregate_element_work` reuses the ordinary conversion implementation, but only
projects element nests. Its output certifies element-axis elimination, not tile
completion or cross-role synchronization. Existing asynchronous/ring admission
is unchanged. Unaggregated TMA, GEMM and effect nodes retain their exact product
identities, event IDs and diagnostics.

The canonical execution/event inventory remains `SourceInput.root`. The
aggregated transfer tree is not a replacement execution tree: product groups
may share one source event, and eliminated element scopes still own source
events. The recursive Program consumer must use the original tree and exact
aggregation product keys together.

Native binding inspection also confirms that GEMM's four bindings are stage
and parity coordinates; GQA's two bindings are drain-slot coordinates. Their
actual definition/use witnesses must be consumed during structural handoff.
This observation does not admit arbitrary data definitions as zero work.

Independent plan and code reviews passed for this bounded increment, including
the empty-domain correction. Full WS normalization, effect-coverage accounting,
four-example end-to-end comparison and public cutover remain pending.

Final native regression: **139 passed in 43.12 s**, no skips, covering
`test_role_aggregation`, `test_ordinary_wiring`, `test_recursive_program`,
`test_vocabulary_adapter` and `test_element_loop_classification`. The run includes
real GEMM/GQA collection with the old visitor disabled, mixed tile/effect
preservation, ordinary GELU/Sum analysis/report tests and role-domain negatives.
It uses the same pinned native environment as the preceding ordinary slice.

## Structural handoff and control-coordinate consumption

`lower_program` extends the existing recursive consumer; it does not introduce
another structural traversal of TIR. Its inputs are the canonical interpreted
tree, exact collected products and the element-aggregation records. Role loops
retain their source identities through the existing normalization and reroll.

Control definitions are accounted for at their actual uses. A binding's
definition witness, including parent aliases, must match the use invocation.
Branch conditions, selector ranges, ordinary access coordinates and explicit
effect operands each have a distinct consumer. An opaque annotation or an
additional data-expression use is not silently absorbed into control metadata.
Entirely inactive uses remain in the consumption ledger.

Private integer recurrence state is already interpreted by the recursive
scalar machinery. Its synthesized coordinate intentionally has no executable
definition witness. Consuming that coordinate requires the same registered
single-element control buffer, a known scalar value and valid scalar access;
it does not require manufacturing a definition for the recurrence. Global
loads are not zero-work control definitions, even when supplied input contents
make their values known. Float private stores are likewise not integer control
state.

A missing branch arm may occupy several disjoint intervals. Strict identity
nodes with no events, products, children or gaps are retained for domain
coverage but do not create actors. Multiple work-bearing intervals of one arm
are not turned into independent copies of a collective operation.

Effect capture uses the same operand helper in the vocabulary and control-use
consumer. Pending effects are reconciled by `(event_id, effect_index)` against
the actual emitted protocol coverage. Barrier initialization is closed only
by the recursive barrier projection; layout metadata remains explicitly outside
the tile-level physical layout model.

### Scope of the current increment

This is an internal handoff, not the public parser cutover. An empty
`protocol_gaps` result certifies only synchronization consumption. It does not
certify role-local data dependencies, first/steady/final physical access
coverage or general conditional emission. Those obligations must remain
visible and acquire their own downstream consumers before public cutover.
Reference comparisons are temporary migration tests, not a second production
parser. No new whole-catalog coverage result is claimed by this increment.

Independent code review identified and corrected unaccounted inactive uses,
opaque metadata uses, hidden original memory reads, duplicate non-contiguous
collective arms and orphan definition witnesses at repeated source invocations.
The final static review passed for this internal scope. Expanded native
regression after these corrections passed **213 tests in 50.31 s**, with no
skips (two separate backend migration probes deselected). This includes the
ordinary GELU/Sum analysis and report bundle checks. The local environment
passed 220 tests but skipped 693 native-dependent tests; local skips are not
counted as native validation.

The final GEMM/GQA migration-reference probes passed **2 tests in 316.16 s**
(18 unrelated tests deselected). Normalized roles/rounds, protocol endpoints
and distances, work, traffic and kernel-body latency matched the reference.
Together with the expanded regression, this increment has 215 native passing
tests. The probes explicitly retain the unconnected ordinary-consumption
diagnostic; these results do not claim the public cutover or a new catalog rate.

### Next consumption-accounting increment

The follow-up read-only review found no demonstrated missing GEMM/GQA edge.
An ordinary summary's incomplete flag alone is not a reason to add a new
admission check. The next increment will associate existing source identities
with actual target consumers:

- unique-version values with the official buffer-flow RAW;
- carried register values with actual target dependencies/carries;
- serial boundaries with the existing completion-order consumer;
- asynchronous owners with the existing queue completion records;
- cross-role accesses with their existing barrier handoff/reuse records.

Reuse product keys, operand identities, canonical bindings and reroll boundary
mappings. Account for SSA's legitimate value renaming without requiring live
access objects to be identical to their immutable source snapshots. Do not
infer completion from actor issue order, reconstruct a global writer search,
or treat missing accounting as proof of a missing target edge. In particular,
the official default RAW is semantic distance zero; different operation window
labels alone do not invalidate that default relation.

Conditional reaching writes, cross-scope SSA exits and unmatched iteration or
partial-region mappings remain separate concrete semantic gaps. Preserve their
diagnostics. A discovered missing dependency requires its own reviewed fix;
this accounting increment does not authorize silently adding or removing edges.

Implementation boundary: share the existing exact product-to-Builder-site join
between ordinary projection and a thin emitted-operand sidecar. The join must
run even when no ordinary summary exists. Record retained product keys,
canonical paths, operand indices, storage identities, access modes, canonical
SSA values and the actual Builder buffer/tensor references and representation
site groups. A representation group may contain conversions; it does not mean
that each source operand occurs in every member's `reads`/`writes` list.

Use `official_buffer_flow`, `official_carried_state` and
`official_tensor_access` as delegation labels, not observed DAG-edge claims.
Existing emitted dependencies, carries, queue and barrier records remain the
authoritative execution evidence and are not copied into another relation graph.
Keep malformed/missing joins as local attribution diagnostics; the sidecar has
no completeness boolean and introduces no admission gate. Serialize it in the
existing emission/report/trace envelope. Bind only retained source products;
removed or template-generated work continues to use the existing transformation
records, not a fabricated source product key.

### Consumption-attribution verification

The shared join now runs without an ordinary summary. Operand delegation is
recorded at the actual Builder-argument construction sites, per source product;
being declared in the global reference cache is insufficient. Independent code
review caught that distinction, and negative tests cover another product's
already-declared tensor, shared buffer and local buffer. Conversions and carried
updates retain the same product's reference group. No backend relations, work,
costs or admission decisions change in this increment.

Native verification on the pinned environment passed 228 tests in 362.08 s,
including GEMM/GQA work, traffic, protocol and exact latency comparisons and
GELU/Sum actual report bundles. An additional 17-test attribution run passed in
152.68 s (13 pure checks overlap the 228-test run; four real-example attribution
checks are additional). All four examples have no attribution gaps, including
GQA SSA names and one-to-many conversion sites. Report and trace serialization
retain these facts without claiming observed DAG edges. Local full-suite results
were 233 passed and 697 skipped; these skips are not native validation.

This increment is attribution wiring only, not public parser cutover or a new
catalog coverage result. The next independently reviewed stage is specified in
`recursive-public-entry-plan.md`.
