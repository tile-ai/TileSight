# Recursive Ordinary Consumption

Status: independently reviewed; bounded ordinary internal wiring approved.
Parent: `recursive-element-classification-plan.md`.

## Purpose and boundary

Connect the interpreted source tree and its collected operation vocabulary to
the existing neutral Program and official TileSight analysis path. GELU and Sum
are the first vertical acceptance cases, not special cases in production code.
The public entry remains unchanged until the common consumer also handles the
required WS and conditional cases.

Do not add another TIR visitor or use the old visitor as a production fallback.
Keep the existing operation vocabulary, normalization, access contracts,
ordinary relation projection, queue interpretation and official analysis.
The old path is only a frozen validation reference during migration.

## Current evidence

Real recursive intake produces three products for GELU and five for Sum.
Ordinary aggregation projects all of them, with no projection or local transfer
gaps. Both summaries are locally complete, but not globally complete.
`ParticipantTransfer.complete` also requires physical accesses and local
demands to be discharged. Local success must not be reported as complete
synchronization or successful kernel analysis.

Before implementation, inventory the actual product keys, consumed element
axes, participant cells, physical accesses, local demands and zero-product
events of these examples. Determine which existing consumer discharges each
obligation; do not remove obligations to make the flag true.
Keep the original incomplete summary immutable. Record downstream discharge
separately; successful relation projection or official analysis alone does not
establish that physical obligations were consumed.

## Consumer contracts

### Exact product identity

The collector owns mutable normalization products and immutable original
snapshots. Dependency interpretation continues to use original snapshots.
Introduce an explicit lookup from `(event_id, product_ordinal)` to the live
product. Preserve source-tree execution order when selecting those products.
Never join by operation name, source text, product count or shape.

Validate missing events, invalid ordinals, duplicate consumption and mismatched
source keys explicitly. These are integration diagnostics, not new restrictions
on the input language. Retain usable facts without claiming complete output.
Do not normalize or rename the source snapshots.

### Launch and loops

Construct the normalization launch inputs once from declared launch axes.
Do not take the narrowed domain of the last operation as the kernel launch.
Reuse the declared thread and grid identities, including singleton dimensions.

Build neutral temporal loops from interpreted loop records. Register the exact
`LoopOccurrence` when creating each neutral loop, rather than reconstructing
identity from names or trip counts later. Eliminate an element loop only when
aggregation records explicitly account for that axis in the corresponding
products. Such an axis must not multiply workload a second time.

### Structure and effects

Consume sequence order and selected structure from the interpreted tree, not
by re-evaluating TIR conditions. Scope wrappers may be removed only while
preserving their diagnostics and effects.

Classify zero-product events by their existing semantic records:

- declarations and structural headers may contribute no work;
- scalar and binding updates retain their interpreted state and diagnostics;
- queue, barrier and fence effects enter the existing protocol consumer;
- unhandled effects and retained nodes remain visible local gaps.

Finalized collection does not mean downstream consumption. Maintain an explicit
consumption ledger so missing work, effects or relations cannot silently vanish.
Use `interpret_queues` with the same collected source; do not replay statements.

### Existing downstream path

Feed the selected live products, declared launch and exact loop occurrences
through existing normalization and emission. Attach the ordinary and queue
interpretations to the resulting neutral Program. Verify relation consumption
against the emitted official objects before calling the existing analysis and
report path. Do not introduce a second cost or scheduling implementation.

## Implementation and validation sequence

1. Record the two real-example inventories and unresolved physical obligations.
2. Implement the identity lookup and generic ordinary structured consumer,
   including launch construction and exact loop registration.
3. Connect the existing normalization, emission and relation consumers in an
   internal end-to-end harness. Do not switch the public entry in this slice.
4. Test missing keys, wrong ordinals, duplicated element counting, immutable
   snapshots, unknown effects, singleton launch axes and temporal coordinates.
5. Run GELU and Sum through official analysis and report generation. Compare
   work, accesses, environment, consumed relations, latency and diagnostics to
   the fixed reference. Explain differences rather than weakening assertions.
6. Obtain independent code review and commit the bounded implementation.

If actual physical obligations require a new semantic rule, stop that part at
the identified gap and review the rule separately. Do not hide it with a
blanket no-work or complete marker.

## Subsequent retirement

Extend this same consumer to WS roles and rounds, conditional selection and
definition materialization. Each extension needs its own concrete review.
Then switch the public entry once and delete replaced structural traversal,
state replay and duplicate element classification.

Final acceptance is the four primary examples, the full test suite and the
identical 273-case catalog compared to the frozen baseline. Report newly
complete cases, retained gaps and regressions separately. During final
acceptance, measure and report only; fixes require a new reviewed slice.

## Review outcome

Independent review approved this bounded slice. Acceptance must reconcile
products, zero-product events/effects, relations and physical obligations
separately. WS, general conditional consumption, B2-B/C and the public switch
are not approved by this review.
