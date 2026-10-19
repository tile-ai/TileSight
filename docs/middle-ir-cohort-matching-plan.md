# Addressed Barrier Cohort Matching

Baseline: `38a3ced`. Status: D2c.1 independently approved after the finite-support,
symbolic-alignment and transaction-reference corrections below. D2c.2 still
requires its own detailed review. This is D2c of the recursive cutover, not its final
acceptance. GEMM, GQA, GELU and Sum must still satisfy the end-to-end and numerical
gate in `middle-ir-cutover-goal.md`.

## 1. Scope and staging

Consume the original `SyncInventory`, `ParticipantTransfer` and recursively
ranked streams. Do not parse another IR, reconstruct source order from a flat
list, enumerate execution rounds, or import the legacy dependency resolver.

D2c has two separately reviewed implementation checkpoints:

1. D2c.1: initialization epochs, arrival cohorts, transaction references, and
   named blocking-wait relations. Memory waits remain explicitly unresolved.
2. D2c.2: memory-wait generation lifting, initialized tokens and the source-local
   progression requirements passed to D3. Its detailed algorithm receives a
   separate review; the requirements below cannot be replaced with wait ranks.

D3 closes operation completion and addressed handoff/reuse. None of these
intermediate records alone claims a completed kernel analysis.

## 2. Initialization epochs

A memory barrier initialized in a temporal scope has a new lifetime for each
execution of that scope. The epoch coordinates are the original temporal axes
in `SyncDeclaration.domain`, not fresh Vars with matching names. Named barriers
have the enclosing physical synchronization identity and no inferred per-loop
reset. Lexically declaring a memory barrier and reusing an allocation name are
different cases.

Refine the existing recursive ranker rather than create a second traversal:

- Carry the declaration's epoch axes on each family and channel total.
- Do not add a loop-prefix offset for a channel whose declaration epoch contains
  that exact loop axis. Prefixes of loops inside the lifetime still contribute.
- When computing a channel total, keep its epoch axes fixed alongside the
  existing coherent coordinates. Integrate only repetitions inside the lifetime.
- Keep epoch-domain guards; an initialization executed only in one branch is
  not silently extended to other executions. An out-of-scope use retains a
  source-local interpretation gap.
- No rank continues across reinitialization. Previously tested declarations
  outside loops keep exactly the same ranks and totals.

This is an explicit contract refinement: `rank` becomes the ordinal inside the
identified lifetime, and `epoch_axes` makes that lifetime visible. There will
not be two public rank interpretations or a user-selectable fallback algorithm.

## 3. Arrival streams and contribution sets

Group by opaque barrier identity, slot and epoch; a participant box identifies
an independent contribution stream, not a serial predecessor of another box.
For the current per-thread arrival vocabulary, its contribution weight is the
product of its original physical interval extents. A split reference to one
call contributes the disjoint cells' union, not the original full width for each
cell. Non-advancing expectations/transactions have no arrival weight.

An arrival stream covers ordinals `[0, N_cell)` within one lifetime. Its original
families carry exact source-coordinate-to-ordinal formulas, including guarded
segments. Do not invert every formula or expand its range to construct cohorts.

The stable-participant rule is explicit:

```text
W0 = sum(weight_cell * [N_cell > 0])
C(g) = sum(weight_cell * [0 <= g < N_cell])
support(g) = 0 <= g < max(N_cell)
aligned = W0 == target
count_satisfied(g) = support(g) AND aligned AND C(g) == target
pending(g) = support(g) AND aligned AND 0 < C(g) < target
unassociated(g) = support(g) AND NOT aligned
```

If the initial participating union has weight `W0 == target`, matching the same
ordinal across these disjoint streams defines an arrival-cohort candidate. A
candidate is count-satisfied where `C(g) == target`, not yet established as one
hardware generation. A suffix with `C(g) < target` is retained
as pending, not labeled an erroneous kernel and not silently truncated. If
`W0 > target`, ordinal alignment is not established: participant replacement or
multiple cohorts within the union need another interpretation rule. Do not
divide all event counts by the target and pretend the correspondence is known.
If `W0 < target`, retain the unmatched contributions without claiming completion.
Both count-satisfied and pending predicates are restricted to `support(g)`;
pending additionally requires `C(g) > 0` and the alignment predicate. Regions
without established alignment remain unassociated, even if a later `C(g)`
happens to equal the target. Do not invent infinitely many empty
pending generations after the last contribution. A slot with waits/transactions
but no arrival stream retains those unassociated facts and has no empty cohort.

Coherent configuration coordinates can remain symbolic in `N_cell`, `W0` and
`C(g)`. Preserve their predicates on records; a proof in one CTA/configuration
must not extend to another. Use the existing safe scalar/domain machinery.
An unresolved rule is a local recorded gap, not a new analysis-admission guard.

Memory-barrier targets come from the declaration's selected count. Named-barrier
targets come from the original call operands and must agree over simultaneous
participants and the cohort being combined. The initial implementation handles
a common resolved positive target; changing/uninterpreted targets retain their
source facts and local gap. Elected arrival streams remain outside this rule
until their contribution union is interpreted; they must not acquire per-thread
weights. Existing elected transaction issuers remain supported independently.

An omitted named/shared-sync target uses the original launch thread-axis extents,
not branch-restricted intervals or reference-cell widths. Missing launch facts
remain a local target gap. Never send a missing operand into TVM's expression
resolver; the review's single-argument storage-sync probe exposed an FFI crash
at that boundary. Full-launch and partial-branch regression cases are required.

Resolve named targets from original call operands, not captured/simplified
`expected_count`. D1 retains `original_counts` in declarations alongside its
display-oriented captured counts so memory-barrier targets use the same safe
original-expression path without another traversal. Narrowing/overflow followed
by algebraic cancellation must not become a certified constant target.

Count agreement alone does not establish generation correspondence: repeated
nonblocking arrivals can reach the current hardware generation before other
participants contribute. D2c.1 therefore emits candidate ordinals only. The
progression rules in D2c.2 must establish the lift to actual generations before
any candidate becomes a dependency. This separation also applies to named
barriers; a blocking call identifies its own arrival candidate but cannot alone
certify the peer stream's nonblocking progression.

## 4. Cohort records and source relations

Add central typed contracts for:

- A contribution stream: participant box, epoch axes, arrival total, physical
  weight, and original advancing event families.
- An addressed cohort family: identity, slot, epoch, fresh symbolic generation
  coordinate (a candidate ordinal until lifted), target, contribution streams,
  count-satisfied predicate, pending
  predicate and source-local gaps.
- A family attachment: original event family, addressed cohort reference and
  relation `family.rank == generation`, with its effective domain and slot
  restriction. Source and target temporal axes remain distinct original objects.
- A named wait: the original `arrive_wait` family and its cohort relation. A
  nonblocking `arrive` contributes but creates no wait endpoint.

The fresh coordinate is only a candidate relation variable, not a substitute
for the original loop variable or an already proven hardware generation. Later
projection solves these equations only after progression establishes the lift.
Distinguish count satisfaction, generation correspondence, transaction obligations
and wait release; do not offer a single misleading `complete` flag.

Each candidate retains `ordinal_gaps` from its contributing stream summaries and
the inventory. Its count predicates describe the retained stream facts; they
are not certified execution counts when these diagnostics are present. D2c.2
must account for these diagnostics before establishing generation relations.
This is an explicit incomplete-interpretation record, not a new entry guard or
a reason to remove unrelated already-interpreted relations.

Expectations and transaction completion facts attach at their existing arrival
cursor. Deduplicate references to the identical original effect across cells,
preserving all qualified domains. Distinct copies remain distinct obligations.
For references to one original effect/owner, compare ranks over the same dynamic
temporal, coherent and epoch instance, projecting away reference-cell physical
coordinates. Mutually exclusive reference cells do not make it safe to attach
the same transaction to different candidate ordinals. If equivalence is not
established over that instance domain, retain a local association gap instead
of choosing a reference. Do not split one original elected transaction into
new issuer subgroups without an explicit issuer-subgroup interpretation.
Expected bytes
and completed bytes are not added to arrival counts. Explicit expectations and
copy-implied expectations retain their original identities for D3 accounting.

## 5. Memory wait lifting: requirements for D2c.2

Neither `wait.rank` nor the waiting role's local arrival cursor determines the
generation universally. In GEMM the ready-wait role does not arrive on the ready
barrier at all. Its progression is connected through the opposite free barrier.

The next checkpoint must combine:

- The declared initial phase and initialization epoch.
- Ordered local waits and arrivals for the addressed slot.
- Symbolic parity transitions, including repeated same-parity waits.
- Cross-role ready/free handoff and reuse progression, with obligations passed
  to D3 rather than assumed satisfied merely because arrival counts match.

The first free-slot wait can consume an initialized token; subsequent reuse
must refer to consumer completion. Repeated waits with unchanged phase may
observe the same completed generation. Equal parity two cycles apart cannot be
merged. A local arrival can provide a lower bound but not universally a unique
generation. Do not resolve ambiguous skipped-generation protocols by selecting
the newest or earliest matching parity without the progression relation.

The chosen algorithm must stay symbolic in trip counts and preserve finite
prologue/body/epilogue boundaries. It must cover the frozen ready/free protocols
before D2c is marked complete. Additional local gaps are reportable facts, not
permission to drop already interpreted relations or add blanket serial edges.

## 6. Concrete required results

- GEMM: each of the three full/free slots has 128 participating arrival threads;
  per-slot totals are 43, 43 and 42, with count-satisfied candidates throughout.
  Two full-slot TMA copies attach to the same current generation without adding
  arrival count. D2c.2 must link ready waits to the same round, and free reuse to
  the consumer three rounds earlier, preserving the first three initialized tokens.
- GQA: ready slots and Q have 32-thread arrival cohorts; free slots combine the
  two 128-thread consumer streams into 256-thread candidates. Named barrier 1 has
  64 count-satisfied candidates and one pending 128-thread tail from the longer
  stream; named barrier 2 has 64 count-satisfied candidates. The initial named-1 arrival is a real
  boundary contribution, not discarded to align source lists.
- GELU and Sum: retain their actual facts, without inventing memory-barrier or
  named-rendezvous work where none exists.

## 7. Validation and review gates

D2c.1 tests include two same-named allocations; separate slots; loop-local
initialization epochs (also nested); a declaration inside a coherent branch;
common source calls split across cells; distinct original copies; no-arrival
waits; unequal role stream lengths; common and inconsistent named targets;
pending tails; too-large participant unions; symbolic coherent branch counts;
nonblocking overtake (count-satisfied but not generation-established);
target 128 with a 128-thread stream of length 2 plus a 64-thread stream of
length 1 (the suffix must remain unassociated, not count-satisfied);
and a billion-round input with constant-size family output.

Check source-to-generation relations using independent enumerated traces in
tests only. Check the exact frozen GEMM/GQA protocols, not replacement kernels.
Run the full prior 582-test suite plus new tests, with elapsed time recorded.
Independent code review and commit precede D2c.2. Plan approval for D2c.1 does not
approve an unimplemented memory-wait algorithm.

Final acceptance remains unchanged: all four examples, complete model/joint
reports, numerical reasonableness and runtime-cost checks, after end-to-end
cutover and retirement of the replaced production mechanisms.

## 8. D2c.1 validation

The independently reviewed plan required finite candidate support, an explicit
symbolic alignment predicate, and original-transaction identity across reference
cells. These are implemented without emitting scheduling dependencies.

R1 initially omitted the examples directory from its test archive: 35 synthetic
tests passed and eight frozen-example tests failed to locate their inputs. This
was a packaging failure, not accepted example evidence. The corrected R1 package
passed 43 targeted tests in 35.66 seconds and 598 regression tests in 121.98 seconds.

Independent code review found two missing boundaries despite the green tests:
an omitted shared-sync target entered the expression resolver as None, and
captured target expressions could hide unsafe original integer arithmetic.
R2 resolved the first and passed 45 targeted tests in 42.49 seconds. R3 also
retains original declaration counts, validates original named operands, and
places ordinal interpretation diagnostics on each candidate.

R3 passed the clean full regression: **604 tests in 119.00 seconds, no skips**.
Independent final review passed **81 tests in 51.00 seconds**, plus separate
multi-dimensional launch-count and int64 arithmetic probes. Earlier independent
epoch/ring-slot integer-oracle checks also passed. No D2c.1 blocker remains.

The frozen GEMM/GQA tests verify candidate totals, pending suffixes and original
attachments. GELU/Sum acquire no fabricated cohorts. They do not yet verify
hardware generation correspondence, operation completion, kernel latency or
report output: those remain D2c.2, D3 and cutover acceptance obligations.
