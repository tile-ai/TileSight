# Recursive Ordinary Consumption

Status: implemented in the internal ordinary path; public cutover remains pending.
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

## Real intake inventory

Both examples declare one full participant cell: `threadIdx=(128, 1, 1)`.
All physical access images below are resolved synchronous collective tiles.
Neither has unresolved local entry reads or deferred scope effects.

| Example | Products | No-work structural events | Physical accesses | Data relations |
| --- | ---: | ---: | --- | ---: |
| GELU | 3 | 11 | Global input read and global output write | 2 RAW |
| Sum | 5 | 12 | Global input read, shared write/read, global output write | 4 RAW |

The no-work events are interpreted block/block-realize, launch attributes,
sequences and element-loop headers. This inventory does not justify treating
arbitrary zero-product operations as no-work events.

GELU's element product consumes axes of extent 128 and 16. Sum's input cast
consumes axes of extent 2 and 8192; its output cast consumes one axis of extent
2. These are already counted in the vocabulary products and must not become
additional execution loops.

## Physical-access consumption contract

Independent review approved recording discharge using existing transfer and
official completion contracts, without adding a new synchronization rule:

- Bind original product/operand, storage, image and participant domain to an
  actual emitted operation through exact product identity.
- Require all interpreted RAW/WAR/WAW relations to be consumed by actual target
  order; a count of successful relations is insufficient.
- Cover shared reads with their existing producer regions. Missing writers or
  unresolved local demands remain gaps.
- Label global input/output fragments only from the existing entry and final
  writer frontiers. A global read following an internal write is not an external
  input merely because its storage scope is global.
- Preserve the original incomplete participant summary. Keep a separate
  consumption ledger; it establishes neither cross-CTA synchronization nor a
  newly discovered hardware barrier.

Multiple participant cells, unbound operands and unresolved regions require
their actual consumers before a complete result can be claimed.

## Implementation and verification

The shared recursive nodes now retain exact scope/leaf event IDs. The
normalization handoff selects live products using event/ordinal keys and
checks their original collector snapshots by object identity. Separate
intakes with identical numeric IDs cannot exchange products. No source
snapshot is renamed by normalization.

Declared launch axes feed normalization once. Counted element axes disappear
only against exact aggregation records. A nonzero-origin singleton temporal
loop retains its `LoopOccurrence` through actual official emission.

The physical-consumption ledger reverse-checks all source physical operands
against the retained access inventory. It records actual target sites,
relation consumption and entry/output fragments without modifying the source
summary. Multi-round temporal physical coverage remains explicitly pending:
spatial subtraction alone cannot establish coverage of first/steady/final
iteration families. This is not a public-path change or a claim that temporal
relations cannot be parsed.

Validation on native TileLang/TileSight:

- Expanded r3 bundle: 641 passed, 521.47 s, exit 0, no skips. Includes the
  existing four-example public path and the new ordinary internal path.
- After independent review strengthened the identity/physical ledger and
  pre-analysis gate, final r4 focused bundle: 107 passed, 23.11 s, exit 0,
  no skips. This is combined evidence, not a claim that r4 repeated the entire
  expanded bundle.
- Local suite: 220 passed, 643 skipped, 3.08 s. Skips are not native validation.

GELU and Sum use the recursive consumer in the internal profile harness, with
the consumption audit before analysis. Both generate JSON, HTML, CSV and
Perfetto reports. Work and traffic match the reference; kernel latency remains
approximately 67.970 microseconds and 36.049 microseconds respectively.

Counterexamples cover cross-intake product identities, missing snapshots,
wrong ordinals, duplicate live products, lost events, unconsumed effects,
double-counted element axes, missing physical operands, missing shared
writers, reverse target order and internal global reads mislabeled as inputs.
An incomplete ledger prevents the internal harness from invoking analysis.

The public translator still uses the old structural entry. The next approved
slice is `recursive-ws-consumption-plan.md`; final catalog acceptance has not
run on a switched public entry.
