# Recursive Synchronization Event Streams

Baseline: `425a157`. Status: independently approved D2b implementation plan.
D2c generation/cohort matching and D3 completion remain separate stages.
The purpose is exact symbolic event ordinals, not a new execution-order parser.

## Inputs and central records

Consume the same `RecursiveNode` root, `ParticipantTransfer` and `SyncInventory`.
Require root identity, and resolve every effect by its original source, original
domain identity and effect index. Do not identify facts through dataclass equality
that deliberately excludes opaque expressions. Effect-list ordering is irrelevant;
the original tree and each leaf's explicit effect index determine order.

Central records in `semantics/contracts.py`:

- `SyncEventFamily`: original effect, physical participant cell reference,
  refined effective domain, identity/slot/channel, optional `SlotVisit`, and
  symbolic zero-based rank. Original operation owner is retained through effect.
- `SyncStreamSummary`: ranked families, channel cardinalities expressed over
  remaining external coordinates, and source-local interpretation gaps.
- `SyncStreams`: original inventory/participant references and summaries.

A channel is `(barrier identity, allocated slot, event stream)` within one
physical participant cell. Memory barriers have separate arrival and wait streams.
Named blocking sync advances the arrival stream once and retains its blocking
endpoint; a nonblocking named arrival advances the same stream. Its wait must
later use its own arrival ordinal, not an ordinal that omits nonblocking arrivals.

Transaction expectation/completion facts retain the current arrival-stream cursor
but do not advance it. Thus two loads and the following explicit arrival can all
refer to the same candidate local generation without multiplying tile work.
This cursor alone does not assert which transaction completes a cohort.
The same transaction can have cursor references in several participant cells.
Its identity remains the original occurrence/owner, excluding cell identity;
D2c/D3 must deduplicate these references before any transaction/byte aggregation.
Such references are not additional elected arrivals and do not inherit that
unsupported issuing-set rank.

Frozen IR includes explicit singleton threadIdx.y/z bindings. A reviewed D2a
arithmetic extension may ignore these only when both the original declaration
and effective range are exactly the zero-based singleton. Original records are
unchanged; genuine multidimensional launches narrowed by a branch are not erased.

## Recursion and arithmetic

Reuse participant-box selection from the current participant implementation;
factor its domain-only intersection into one helper rather than copying source
condition logic. Do not recompute election per cell. Explicit per-thread events
are rankable in cells; elected arrivals need an issuing-set stream, not a chosen
physical lane. Initially retain elected arrivals as an explicit unranked gap
rather than treating them as one arrival in every cell. This does not exclude the
frozen GEMM/GQA protocols, which use explicit per-thread barrier arrivals.

An event family is supported on an exact rectangular domain, optionally restricted
by one slot residue class. Use original slot operands from call arguments or copy
annotations; captured/simplified D1 operands are not arithmetic proofs. Constant
boundary slots are admitted without manufacturing a temporal axis. Ring slots use
D2a normalization against the actual defining temporal axis. Multiple varying
slot axes or unsupported arithmetic retain a local gap.

Each recursive summary retains counting terms, one per advancing event family.
A term is its domain and slot support, not another copy of the work. Count a
subtree relative to a set of fixed outer axes:

1. Sum temporal axes introduced within the subtree; multiply independent exact
   interval sizes, or use the residue-class visit count on the slot axis.
2. Keep outer temporal and coherent coordinates symbolic. Their interval/residue
   membership contributes an indicator, not a count over those coordinates.
3. A loop-prefix query sums only coordinates before the current original loop
   variable. Clamp the stop to the term's effective interval. This is necessary
   when a loop contains disjoint conditional intervals: an earlier branch's
   prefix can already be exhausted while a later branch is active.
4. Check derived int64 arithmetic and total counts. Do not allow widened prefix
   expressions or products to overflow. Preserve opaque axis identities.

An interval indicator equal to its original axis declaration range may be
replaced by one: all executions of that axis satisfy it. Do not use a leaf's
restricted analyzer to erase narrower branch guards. Remaining predicates and
axis identity still have to be interpreted.

Sequence composition offsets every child's rank by the preceding children's
channel counts. Branch composition unions guarded counting terms and leaves
alternative ranks unchanged; it does not order the two arms. Child domains must
come from the existing exact partition, and unresolved conditions remain gaps.
Because guards are disjoint, symbolic counting never treats mutually exclusive
arms as simultaneous events.

For a temporal loop, add the body's channel prefix over earlier iterations to
each body family rank. Pass the same counting terms upward; the enclosing query
can sum this loop's full domain. This also handles rectangular nested loops:
inner counts contribute to outer prefixes, without materializing iterations.
Correlated/nonrectangular domains are not silently replaced by rectangular hulls.
Selector nodes already eliminated an iteration axis and are ordinary wrappers.
Parallel-element axes do not acquire a serial rank.
In this first stage, synchronization beneath either a serial-element or a
parallel-element axis remains an unranked local gap. Neither axis is omitted
from a purported complete count. A future serial-element rule requires review.

Wrappers preserve state. Prologue, body and epilogue are ordinary sequence
children, so earlier segment totals naturally offset later event ordinals.
No reset occurs at a syntactic loop boundary. Common operations shared by roles
retain their original work-owner identity; event references do not add work.

Implementation may recursively cache subtree term lists and count expressions.
Complexity is bounded by source families, physical cells and allocated slots,
not trip count, threads, CTA count or the square of candidate data writers.

## Incomplete interpretation

Uninterpreted events remain visible in the inventory. An uncounted event in a
channel makes downstream ordinals of that channel uncertified; do not silently
skip it and present later ranks as exact. A gap with unknown barrier identity
may affect every relevant channel in that scope. Retain partial expressions and
diagnostics separately from the summary's completeness status.

This stage does not equate rank with generation, combine arrival contributions,
consume parity, discharge transactions, emit dependencies or produce latency.
It is a necessary input to the reviewed generation-matching stage, not its proxy.

## Tests and concrete handoff

Use small enumerated event traces only as independent test oracles. Validate:

- Two arrivals in one iteration; independent arrays/slots; repeatable rank after
  reversing the inventory list but not the source tree.
- A prologue arrival, a loop of arrivals and a tail arrival form one stream.
- `if k < split`/else and missing else; interval-union branches and mixed
  thread/temporal predicates retain exact ranks and no cross-role source order.
- Nested rectangular loops and loops inside branches; a common event before or
  after a role split; empty loops and nonzero origins.
- Distinct loop variables with identical names; slot selectors do not multiply
  ordinals; parity is not used to select a rank.
- Transaction events share an arrival cursor without advancing it; named sync
  and nonblocking arrive share one stream.
- An unknown/unrankable event does not silently disappear from rank accounting.

Use the frozen captures (not handwritten replacement kernels). GEMM's three-slot
arrival/wait streams and GQA's five memory-barrier declarations plus named IDs
must have exact symbolic ordinals over prologue/body/epilogue. In particular,
named barrier 1 has 64 events on consumer 0 and 65 on consumer 1, including its
initial and final nonblocking arrivals; do not truncate the longer stream.
GELU/Sum must retain their actual synchronization facts without invented WS roles.

Run all 552 existing regression tests plus the new suite. Independent code review
and a commit precede D2c. Four-example end-to-end numerical acceptance remains open.

## Validation record and D2c handoff

The independent plan review approved the recursive-count design after requiring
explicit element-axis gaps and shared identity for multi-cell transaction
references. Real frozen GEMM/GQA captures additionally required preserving
original facts while recognizing declared singleton y/z thread dimensions; the
reviewed arithmetic rule and positive/negative cases are recorded above.

R4 passed 581 tests in 89.70 seconds. Independent review found a missing negative
case despite that result: an active TMA source call can elect zero issuers. R5
keeps the source fact in the inventory but generates no active transaction
obligation and does not advance the arrival cursor. The regression includes a
following explicit arrival to check its ordinal remains zero.

R5 independently passed 66 stream/arithmetic tests in 21.11 seconds. An additional
60 randomized Python event-trace oracles covered nonzero origins, conditional
segments, distinct nested loops inside branches, three slots and boundaries.
Final independent code review passed with no remaining D2b blocker. The clean
full R5 regression passed 582 tests in 105.39 seconds, with no skips.

D2c must preserve the initialization epoch: a barrier declared/initialized inside
a temporal scope is reinitialized for each execution of that scope. Its
declaration domain identifies those epoch axes. The globally ranked event stream
must not be mistaken for a generation that continues across initialization.
Arrival cohorts, parity lifts, repeated waits and completion remain unimplemented
by this checkpoint; no end-to-end latency acceptance is claimed here.
