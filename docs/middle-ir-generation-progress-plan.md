# Symbolic Barrier Progression

Baseline: `4814bd7`. Status: D2c.2a independently approved with the lexical
lifetime and explicit cursor-lookup rules below; D2c.2b is not yet approved.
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

Sections 2-4 define the required relation semantics. Before implementing the
progression matcher (D2c.2b), specify and independently review the exact recursive
frontier summary, coordinate-equation normalization, finite-boundary treatment
and feedback composition algorithm. This must consume the cursor map above,
not restart interpretation or use a global candidate-writer search. It must
respect each candidate's `ordinal_gaps` and distinguish count satisfaction,
generation correspondence and transaction completion.

No memory-wait or named progression algorithm is approved merely by approving
the cursor refinement. Conversely, this staging does not reduce the goal to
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
