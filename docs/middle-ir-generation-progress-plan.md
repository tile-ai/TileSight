# Symbolic Barrier Progression

Baseline: `4814bd7`. Status: D2c.2a independently approved with the lexical
lifetime and explicit cursor-lookup rules below. D2c.2b source occurrence lookup
(section 5.1) passed implementation review; the section 5.2 progression matcher
has not been approved for implementation.
D2c.1 provides count-qualified ordinal
candidates, not hardware generations. This plan continues D2c.2 without a second
parser, a legacy comparison path, round enumeration, or new admission guards.
Uninterpreted relationships remain source-qualified gaps. Four-example latency
and report acceptance remains mandatory after D3 and cutover.

## 1. One recursive source-order representation

The stream ranker already computes every channel's prefix counts at each source
point, but retains only the row's own channel. Retain that computed information
as a finite cursor map on `SyncEventFamily`; reuse `SyncChannelCount` rather than
introduce another expression/count implementation. Keys are opaque declaration
identity, addressed slot and channel. Counts remain symbolic in original axes.

Cursor values mean **events before this endpoint**, not elapsed time or completed
tile work. Their existing upper bounds and initialization epochs remain attached.
Absent entries mean zero only for a known, interpreted channel in the same
lifetime; absent inventory/stream interpretation is not a zero-count certificate.

Sequential composition adds preceding subtree counts to all cursor keys, not
only the row's own key. Branch composition keeps guarded alternatives, never
sibling order. Loop composition adds symbolic prefix counts while respecting
each channel's initialization epoch. A cursor whose epoch axes are not in the
receiving row's domain does not escape that lifetime. Also require the receiving
source to be inside the declaration's lexical scope and effective domain;
an inner block declaration with no temporal axis must not leak merely because
its epoch tuple is empty. A named barrier does not
acquire an artificial loop-local reset. The row's existing rank is exactly its
own channel's before-cursor; existing ordinal results must remain unchanged.

Keep a separate `release` channel for blocking named sync. Its source operation
has two ordered endpoints: arrival contributes first, then release waits for the
cohort. The source row's cursors describe the point before its own arrival; the
release counter advances only for subsequent operations. A nonblocking named
arrival never advances this release counter. Existing mbarrier `wait` channels
already count blocking waits passed before a later source point. WGMMA waits
do not enter either addressed-barrier release channel; D3 interprets their
asynchronous operation-completion meaning.

Named release is an internal count term only: no extra source family, tile work,
arrival contribution or transaction obligation. Its totals/cursors are not
included in cohort arrival weights.

A centralized `lookup_sync_cursor` returns a count plus diagnostics. It validates
the row/summary's original identities, known declaration/slot/channel and lexical
and epoch scope. Inventory or this summary's ordinal gaps yield an unknown
result, not zero. In an interpreted channel/lifetime, a missing prior event is
known zero. Consumers must use this lookup rather than `dict.get(key, 0)`.
The map may explicitly materialize zero entries for known local channels, but
that does not remove the diagnostic check.

This is checkpoint D2c.2a. It is a ranker refinement, not a claim that its cursors
alone prove hardware progression. Independent plan approval precedes code;
independent review and full regression precede commit.

## 2. Access-group anchors

For a wait on addressed barrier A, use the local before-arrival cursor of a
source-related counterpart B as a candidate access-group coordinate q. The next
B arrival, when it exists, has ordinal q. Two waits with no intervening B
publication share this anchor; the waits do not advance q merely by repetition.

Pairs originate from recursive local blocking-release/publish frontiers. Do not
enumerate unrelated operations or invent a pair from matching variable names,
loop counts, parity spelling or barrier names. Retain original source/target
axes and effective domains in every relation. Source order must establish that
the candidate publication exists after the wait; a cursor beyond the final
publication is a boundary fact, not an invented next operation.

Check every contribution stream, not merely one source path. An arrival between
two waits changes the anchor. Extra ungated publications, a wait that is not
followed by the candidate publication, and multiple incompatible counterparts
remain explicitly unassociated. Do not turn these into all-role serial edges.

## 3. Memory-barrier progression

For a ready/free pair, the symbolic obligations are:

```text
free(q - 1).release -> ready(q).arrival     # q=0 uses the initialized free token
ready(q).release    -> free(q).arrival     # every free contributor participates
```

This establishes the feedback needed for the next visit to the same slot.
Validate original parity expressions over the full effective domain; an unsafe
expression must not become valid because its captured form simplifies. Ordinary
ready waits target q, free waits target q-1. These are consequences of the source
feedback and initialization, not default assignments based on parity alone.

The initialized token also requires a boundary argument: the peer cannot advance
that free barrier before the first wait, because its publication is gated by
the ready release that follows the first wait. A peer that can independently
arrive before `wait(initial_phase XOR 1)` is not an initial-token certificate.

The frozen GEMM has three independent addressed slots; GQA has two for each K/V
ready/free pair, with both 128-thread consumers contributing to a free cohort.
Prologue and epilogue facts are included. In particular, GQA's previous-V uses
shifted loop coordinates; it is not aligned by the printed variable name.

A one-shot barrier is separate: with one possible count-satisfied generation,
no later arrival and a wait that cannot be released in the initial phase, its
only release candidate is generation zero. This covers GQA's Q barrier without
inventing a ready/free pair. Same-parity repeated observations do not create
additional generations.

## 4. Named-barrier progression

An `arrive_wait` refers to its own arrival candidate before its blocking release.
It must not be transformed into a wait-before-arrival self dependency. In the
frozen GQA, source order gives:

```text
C1(q).release -> consumer0.C2(q).arrival
C2(q).release -> consumer1.C1(q + 1).arrival
consumer0.C1(q).release -> consumer0.C1(q + 1).arrival
consumer1.C2(q).release -> consumer1.C2(q + 1).arrival
```

The initial consumer1 C1 arrival and consumer0's first C1 arrival seed C1(0).
The positive-shift feedback establishes subsequent progression. Without the
initial contribution, two first releases may depend on each other; count
agreement alone would not resolve that boundary. Preserve the final unmatched
128-thread C1 contribution as pending, not an error or an invented release.

These endpoints order issue/control. They do not imply a preceding asynchronous
matrix operation has completed; its WGMMA wait(1)/wait(0) is handled by D3 at the
actual source position.

## 5. Remaining detailed design gate

Sections 2-4 define the required relation semantics. D2c.2b consumes the existing
recursive cursors, not a new statement traversal or a global candidate-writer
search. It respects each candidate's `ordinal_gaps` and distinguishes count
satisfaction, generation correspondence and transaction completion.

### 5.1 Exact source occurrence lookup (implementation review gate)

An arrival ordinal is not a source coordinate. Introduce `SyncOrdinalMap`, a
partial inverse for **one family and one advancing channel**. Keep the original
family, channel, fresh ordinal variable, original-axis coordinate substitutions,
finite image predicate, numeric image bounds and local diagnostics. The original
domain, participant cell, initialization epoch and coherent parameters remain
reachable through the family; they are never discarded. No hardware generation
is assigned by this type.

`build_sync_ordinal_map(streams, summary, family, channel=None)` accepts the family's advancing
channel, or `release` for a named `arrive_wait`. The latter uses that row's
release-before cursor, **not its arrival rank**: a preceding nonblocking arrival
changes only the arrival ordinal. It does not create a second source operation.
An absent own release cursor is zero only for a row produced by the interpreted
stream ranker; the public builder therefore takes the owning streams/summary and
uses `lookup_sync_cursor` for both channels. Unknown stream/lifetime facts remain
diagnostics. Nonadvancing transactions are not invertible arrival occurrences.

For each temporal axis outside the channel initialization epoch, obtain the
effective finite interval. For the family's addressed-slot visit, replace its
axis with `first + period*n`; otherwise use `lower + n`. Bind `n` to the exact
finite count. Singleton axes are still reconstructed but do not create a free
coordinate. Preserve all epoch and coherent axes in the original context.
If the addressed-slot visit varies on a retained epoch axis, its residue and
effective bounds are included explicitly in the map image. Keeping the epoch
variable alone does not preserve which slot exists in that lifetime.

Expand bindings and check finite-width arithmetic before simplifying the rank.
Extract the affine form `base + sum(stride[j]*n[j])` using the existing expression
safety logic. A cast may be removed for coefficient extraction only after its
whole effective range is known to be representable. Coefficients and base must
be integers in this initial implementation. Unsupported arithmetic produces a
source-local diagnostic, never a whole-kernel guard or an invented zero.

For the remaining nonsingleton axes in source nesting order, require positive
strides and `stride[j] > sum(stride[k]*(count[k]-1), k>j)`. This gives a unique
lexicographic inverse and includes ordinary mixed-radix nests and sparse rank
images such as `4*i+j+1` with `0<=j<3`. Decode `q-base` by successive floor
division/remainder by each stride. The exact image predicate requires the finite
outer bounds, every decoded digit in its range, and final remainder zero. Return
the original coordinate `first+step*digit` (with its original dtype) for each
axis. A constant ordinal is invertible only when **every** non-epoch temporal
axis has one occurrence; an unaccounted varying axis cannot be dropped.

The mapping is a guarded relation: callers must retain its image predicate and
source domain when using substitutions. Bounds are not a replacement for sparse
image membership. This helper alone does not choose between different families;
the progression consumer must establish disjoint family images on overlapping
participant/epoch/coherent domains before claiming a unique source occurrence.

Validation before committing this substage: constants and singletons; nonzero
loop origins; slot strides; sparse and rectangular nested ranks; repeated same
channel events; named prime/release ordinal distinction; alias loop variable
names; empty/unsafe/non-affine/noninjective maps; initialization epochs and
coherent branch domains; exhaustive small-domain inverse/forward equivalence;
billion-round constant-size maps; all frozen GEMM/GQA advancing occurrences;
GELU/Sum must acquire none. Run the existing 619 parser regression tests, obtain
independent code review, and commit. This is a coordinate lookup milestone, not
barrier closure or four-example acceptance.

### 5.2 Local gate/publication matching (not yet approved for implementation)

For a candidate wait A and publication channel B in the same participant stream,
the before-B-arrival cursor gives `q`. Lookup B(q) through its ordinal maps with
actual finite image and lifetime membership. At that publication, the A wait
cursor minus one locates the latest prior A wait. Its before-B cursor must still
be q. This provides a local blocking gate, not a generation label. Repeat waits
before one publication share q; validate **all** such wait families, including
their raw parity expressions, not only the final wait. Unmatched tails remain
visible and do not silently count as complete protocol coverage.

Candidate channels come from the row's existing cursor keys and local channel
inventory. Several channels can be genuine predecessors; matching must not
select the first name or require a unique counterpart when equivalent chains
exist. Before accepting a ready/free feedback certificate, include every
contributor, the initial boundary and the finite tail. The final rule for
composing multiple compatible local gates must be independently reviewed.

Named barriers use the same lookup on `release` ordinals, then map the located
blocking row to its own arrival/cohort ordinal. These two ordinals may differ.
An arrival at q followed by its own release is never a preceding release gate.
The planned finite q/q-1 feedback composition must still be reviewed against
initial cycles, multiple possible gates, pending tails and self-blocking cohorts
before implementation. Neither two-layer acyclicity alone nor count alignment
is treated as sufficient generation evidence.

No memory-wait or named progression algorithm is approved merely by approving
the cursor refinement or ordinal inverse. Conversely, this staging does not reduce the goal to
cursor tests: all frozen protocols and four-example end-to-end acceptance remain.

## 6. Cursor checkpoint validation

Required tests for D2c.2a:

- Own-channel rank equals its cursor; prior ranks and totals are unchanged
  except for the explicit new named-release channel.
- Two memory waits before one counterpart arrival have the same publication
  cursor; an intervening publication changes it.
- Named blocking sync advances arrival and release for later source operations;
  nonblocking arrive advances only arrival; the current row cannot observe its
  own release. Explicit/implicit WGMMA waits do not create named releases.
- Guarded sequences, sibling loops, nested rectangular loops, slot selectors
  and mixed thread/temporal alternatives retain the existing exact counts.
- Lifetime-local cursors reset at initialization; outer-lifetime cursors continue
  across inner initialization; inner epoch coordinates never leak to an outer
  source endpoint.
- An inner block declaration with no temporal axis does not leak a cursor into
  an outer successor. Cross-channel cursors for an outer barrier remain visible
  inside and after an inner initialization. Unknown effects prevent a missing
  key from being returned as a certified zero.
- Frozen GEMM: the free wait has the corresponding full-arrival cursor and the
  full wait has the corresponding free-arrival cursor, each per slot.
- Frozen GQA: ready/free cursor anchors retain prologue/body/epilogue offsets;
  C1 prime is included in subsequent arrival cursors but not release cursors.
- GELU/Sum have no fabricated addressed-barrier releases; a billion-round loop
  keeps constant family/map size relative to its source and slot inventory.

Run all previous 604 tests and the new suite in a clean candidate; record time,
independent review and a separate commit. Production latency remains unchanged
until the reviewed cutover.

## 7. D2c.2a validation

The implementation reuses the ranker's count/offset composition. Cursor lookup
checks original occurrence ownership, declared channel/slot, lexical containment,
effective-domain containment and stream diagnostics. Named release is a separate
internal count term; source-family and arrival-weight counts remain unchanged.

The clean candidate passed **64 focused tests in 51.00 seconds** and **619
recursive-parser regression tests in 102.96 seconds, no skips**. Frozen GEMM and
GQA cursor anchors match the corresponding per-slot publication ordinals,
including GQA's initial named arrival; GELU/Sum acquire no fabricated streams.

Independent final review passed **64 tests in 51.28 seconds**. An additional
60 randomized nested-loop/conditional/three-slot traces checked 2,214 cursor
assignments, including arrival and named-release channels; all matched. The
review found no remaining D2c.2a blocker.

This approves only source-qualified control cursors. Blocking-release counts
describe source progression, not already-established runtime generations.
D2c.2b progression matching, D3 completion/handoff, production cutover and final
four-example numerical/report acceptance remain open.

## 8. Source occurrence lookup validation

The section 5.1 implementation adds one central `SyncOrdinalMap` contract and
`dependencies/sync_ordinals.py`. It consumes the existing owned cursor lookup,
retains original occurrence/epoch/coherent domains, and produces exact guarded
coordinate substitutions. It neither selects a peer family nor assigns a
hardware generation. Named release and arrival ordinals remain separate.

All 12 frozen GEMM and 44 frozen GQA advancing event families have exact finite
inverses, verified by enumerated small-domain test references only. Production
maps remain symbolic; the large-loop tests contain billions of iterations with
constant-size output. GELU and Sum acquire no artificial synchronization maps.

Independent review found an omitted slot predicate when the addressed-slot axis
was also an initialization epoch. The final implementation keeps that retained
axis's original range and residue in the map image. Independent final review
passed 21 focused tests in 20.77 seconds and 117 additional negative-origin,
epoch, slot and out-of-domain checks. A further 40 randomized nested/sparse/slot
cases checked 220 family inverse maps. No remaining blocker was reported for
section 5.1.

The clean final candidate passed **640 parser regression tests in 114.91 seconds,
no skips**. This includes the prior 619 tests and 21 new ordinal-map tests.
The source code and tests were mirrored exactly to the integration worktree;
unrelated modifications to the central contracts file are excluded from the
commit. Section 5.2 generation matching, D3 completion and final production
cutover/four-example acceptance remain open.
