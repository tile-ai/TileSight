# Source-Bounded Transaction Generation Association

Baseline: `8618240`. Status: B1 implemented, independently reviewed and validated.
This is Slice B1 of `middle-ir-transaction-handoff-plan.md`. It associates
transaction issue/expect occurrences with generations; it does not yet sum
generation byte obligations, establish asynchronous completion, or emit
Program dependencies.

## 1. Inputs and preserved identities

Consume `TransactionFacts` and `MemoryGenerations` from the same original
inventory and participant partition. Address means allocation identity,
slot and initialization epoch. Preserve original owner, source and dynamic
coordinates, including nonzero origins and identically printed distinct axes.

The transaction's implicit expect and completion effects describe one copy.
Determine its generation at issue/expect; the asynchronous completion inherits
that association. Its later effect index is not a physical completion time.
Explicit expect instructions remain separate byte obligations, not overrides
of implicit ones and not heuristic matches to equally sized copies.

Transaction families do not advance the arrival channel. Two different copies
can have the same arrival-before cursor. Therefore never invert that cursor as
the transaction's occurrence rank. Keep original transaction coordinates as
the query domain and invert only existing advancing arrival/wait families.

## 2. Query context, not another parser

Add a small source-query context adapter for the existing occurrence lookup
protocol: original effective domain, slot-visit condition, epoch parameters,
checked expression substitution and guarded implication. It has no synthetic
ordinal. Reuse `_Index.locate`, advancing-family inverses and the checked
arithmetic already used by synchronization interpretation.

Its applicability domain includes original temporal/coherent ranges and the
slot visit. Participant identity is retained separately. Do not merge physical
thread predicates across roles or compare independently declared loop variables
by printed name. Source inverse images and shared-parameter bounds remain
explicit in each projected witness.

Cross-participant lookup may select an existing contributor's summary while
retaining the transaction query domain. It must check epoch identity and shared
parameters exactly as same-participant lookup does. It does not establish a
source-order edge between arbitrary roles.

## 3. Upper boundary from a required local arrival

For a transaction reference in a contributor cell, let q be the original
arrival-before cursor for the addressed slot.

Under an existing count-aligned progression, that cell has not yet supplied
its q-th required arrival. Therefore this barrier cannot already have completed
generation q: the transaction's active generation is at most q.

Locate the q-th arrival family to identify that required contribution and its
source domain. Require:

- The original transaction reference belongs to that cohort's contributor cell.
- The arrival inverse covers the applicable transaction domain without an
  ambiguous source occurrence.
- Allocation/slot/epoch agree and the cohort's count/domain facts apply.
- The selected memory progression includes this cohort.

This is an upper bound, not a claim that the future arrival has executed or
that the kernel is live. A missing future arrival does not become a fabricated
publication. A transaction from a noncontributing role has no such local upper
bound and remains an explicitly unassociated source region in this slice.

## 4. Lower boundary from initialization or observed completion

Initialization gives lower bound zero in the current epoch.

For stronger lower bounds, use only a returning source-preceding wait with an
existing generation assignment. The relation is conditional on reaching the
transaction after that wait; it is not a prediction that the wait must return.

### 4.1 Same-barrier observation

Locate the latest preceding wait in that source channel. If its assigned
generation is g, completion of that wait gives a lower bound g+1.
Retain its wait-return endpoint and coordinate relation as a witness.

### 4.2 Reciprocal observation

A predecessor wait on a peer barrier can supply a lower bound through an
existing reciprocal certificate. Do not hardcode `free(g) -> ready(g)+1`.

Instead:

1. Locate the preceding peer wait and its established peer generation h.
2. For h >= 0, locate the peer cohort's contributing publication occurrences
   at h using their original advancing arrival inverses.
3. At a peer publication, locate its preceding wait on the target barrier.
4. Project that wait's established target generation g through the publication
   coordinates into the original transaction domain. A returning peer wait
   implies that required peer publication occurred after target wait(g);
   consequently the target generation is at least g+1.

Each used contributor must belong to the same certificate. Preserve the
intermediate wait/publication witnesses and their applicability domains.
One qualifying required contribution supplies a sufficient lower-bound
witness; alternative contributors are alternatives, not extra copy work.
Multiple guarded witnesses may be retained without choosing a global schedule.

An assigned peer generation -1 is the certificate's initial-token case:
it gives only the epoch's lower bound zero, not a real negative-generation
completion. Do not look up an arrival at -1.

## 5. Association and partial coverage

Where lower and upper bounds coincide, emit the addressed generation and all
source conditions/witnesses used. A useful initial case is q=0: initialization
plus the outstanding required arrival bounds the transaction to generation 0.

After a participant's arrival, q has advanced, but an earlier generation can
still have outstanding arrivals or transactions. Bounds need not coincide.
Preserve that region as unassociated instead of assigning q or q-1 by position.
This slice need not implement all such late-expect protocols.

Equivalent alternatives may coexist, but overlapping alternatives with different
generation expressions must be recorded as conflicting associations and removed
from the established portion of that region. Do not use first-match priority.

Keep a source-family record with:

- The original transaction or explicit obligation and its qualified reference.
- The candidate cohort and original issue/expect domain.
- Guarded generation alternatives, each with boundary witnesses.
- The residual source-domain condition not covered by those alternatives.
- Local interpretation gaps, plus all input inventory/candidate/ordinal and
  progression diagnostics.

For a collective copy, distinct physical references are facts about the same
original issue. Do not multiply the byte amount by the number of references.
Preserve the per-reference associations for subsequent consistency/coverage
composition; do not claim a whole-copy generation from one reference alone.

No universal completeness/admission boolean. Known relationships survive
unrelated unassociated regions. Neither equality of byte totals nor parity
alone is an association rule.

## 6. Implementation scope

Central contracts live in `semantics/contracts.py`; the bounded consumer lives
under `semantics/dependencies/`. Reuse the existing advancing occurrence
lookup; do not change its ownership rules to admit nonadvancing transactions.
If extracting a shared source-query helper is necessary, preserve existing
public outputs and run their regressions.

Do not change payload accounting, memory-generation assignments, named
progression, queue completion, owner requirements, work totals or Timing.
Byte closure and data handoff remain later reviewed slices.

## 7. Verification

Tests must cover:

- One-shot copies before the required arrival; two copies sharing one slot but
  retaining separate identities.
- Ready/free loops with one, two and three slots; nonzero loop origins;
  split prologue/body/epilogue sources and independent loop coordinates.
- Reciprocal orientation determined from existing assignments, not names.
- An expect after its local arrival with prior-generation work still pending:
  no automatic next-generation assignment.
- An arrival followed by an established same-barrier wait and then expect:
  a subsequent required arrival can permit convergence to the next generation.
- Repeated waits and parity wrap do not advance generation by observer count.
- An unrelated peer wait or another allocation with the same name cannot
  establish a bound.
- Initial tokens, missing arrivals, incomplete contribution domains, missing
  wait assignment, mismatched epoch and conflicting conditional witnesses.
- Multiple physical references retain one copy/byte owner.
- Nested independent same-name axes and initialization inside an outer loop.
- A symbolic billion-round case remains finite in source size.
- Frozen GEMM has per-slot A/B generation floor(k/3); GQA's two half-Q copies
  associate to generation zero and K/V to their respective floor(k/2).
  GELU/Sum acquire no artificial transaction-generation relations.

Use independent small-domain reference ordering/count examples as an oracle;
do not generate expected answers by calling the same inverse helper.
Run all prior 851 parser regressions plus new tests in the pinned environment,
record elapsed time, obtain independent code review, and commit only after
both gates pass. The four-example end-to-end numerical/report gate remains
mandatory and separate.

## 8. Implementation checkpoint

`dependencies/transaction_generations.py` consumes existing transaction facts
and memory associations. `_BoundaryQuery` retains original source coordinates
without constructing an ordinal for a nonadvancing event. Advancing endpoint
inverses supply the original wait/publication witnesses.

Every alternative for a given reference uses the same checked upper expression
q. A different lower witness is admitted only on its equality-to-q condition;
it cannot introduce a contradictory generation through first-match ordering.
Physical references remain separate records with a shared original copy owner.

Next-arrival lookup is active only on the cohort's supported count domain.
The residual is still computed from the entire original transaction domain.
This preserves known prefix associations when the final source suffix has no
next arrival, rather than deleting the whole family or inventing a tail event.

R1 (`/tmp/transaction-generations-r1.YxYQQl`) had 15 failures and two passes in
14.89 seconds: explicit TIR EQ constructors mixed int64 coordinates with int32
Python constants. R2 fixed the typed constants and passed 15 tests in
18.80 seconds; its two failures were frozen-example test-oracle omissions of
coherent CTA coordinates, not production association gaps. The tests now
bind those coordinates from the original domain.

R3 (`/tmp/transaction-generations-r3.ns63QU`) passed the expanded 23-test
focused suite in **25.81 seconds**. It covers both reciprocal orientations,
repeated waits, after-arrival residuals, a subsequent returned wait establishing
the next generation, multiple physical references, nested initialization,
distinct same-name axes and a billion-round symbolic case. GEMM's copy
references retain floor(k/3); GQA's Q references retain generation zero and
K/V references floor(k/2), qualified by their slots and original source domains.
Independent code review passed. Its separate focused execution passed
**23 tests in 20.38 seconds**. An independent probe used producer origin 5,
consumer origin 13, distinct axes with the same printed name, three slots and
nine rounds: all 33 in-domain/out-of-domain coordinate checks passed without
residual peer coordinates. The complete parser regression passed in the same
frozen R3 candidate: **874 passed, no skips, 339.20 seconds**. This validates
per-reference association, not whole-copy byte closure or end-to-end latency.

## 9. Next-slice interface precheck (not implementation approval)

The independent follow-up recommends separating whole-copy association and
byte-obligation collection from later byte closure:

- Collect B1 references by original copy identity, preserving conditional
  coverage, conflicts and residual regions. WGMMA's all-thread completion AND
  is not the TMA issuer-coverage rule.
- Reuse the original per-occurrence amount, which already includes issuer
  multiplicity. Never sum it once per reference cell.
- Preserve separate implicit/explicit expected-byte additions and copy
  completion-payload obligations. An explicit expect adds to, rather than
  overrides, an implicit expectation.
- Keep each obligation's source domain and generation relation. Several dynamic
  source instances can map to one generation; counting each static family once
  is not sufficient.
- A completion-payload obligation is not an observation of completed bytes.
  Equal totals alone do not imply completion, a returning wait or reachability.

That next slice requires its own detailed plan review before implementation.
