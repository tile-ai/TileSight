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
