# Symbolic Barrier Progression

Baseline: `4814bd7`. Status: D2c.2a independently approved with the lexical
lifetime and explicit cursor-lookup rules below. D2c.2b source occurrence lookup
(section 5.1) passed implementation review. Section 5.2 memory-generation
matching passed independent implementation review and 681 parser regression
tests; section 10 records the final evidence. Named progression and D3 remain
separate, unfinished checkpoints.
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
the ready release that follows the first wait. Retain all prior waits on the two
addressed channels as described in section 5.2; the initial token is not proof
that its wait statement is reachable. A peer that can independently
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

### 5.2 Memory-barrier gate/publication matching (implementation reviewed)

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

#### Bounded occurrence lookup

Build an index of the existing maps by participant summary, original barrier
identity, addressed slot and channel. No new source traversal is required.
For an arrival-family map with ordinal q, express a cursor at that occurrence
by substituting the map's original-axis coordinates. The original expression
must be safely expanded in its own domain first, before applying substitutions.
The receiving context retains its coherent/epoch bounds and q's finite range.

For a queried prior-wait ordinal r, each source wait map contributes a guarded
piece: its exact image at r, its retained epoch/coherent domain bounds, and its
original coordinate substitutions evaluated at r. A retained parameter must be
the same original axis available in the receiving context; matching printed
variable names is forbidden. Both family maps must have the same initialization
epoch for a ready/free certificate. Missing/overlapping applicability cannot be
interpreted as a unique occurrence. Preserve pieces and require their disjunction
to cover the receiving image, with pairwise-disjoint active pieces. Use the
existing finite-domain analyzer; inability to simplify a predicate remains a
local relation gap, not a kernel rejection. Never enumerate q or grid points.

Source-domain checks include the physical participant cell and declaration
lifetime. The ordinal map image already contains slot conditions on retained
epoch axes. Boundary prologue/body/epilogue pieces may have different source
loop axes but are associated through the same channel ordinal, not the axis name.

#### Candidate local gate A -> B

Candidates are addressed channels observed in a common participant stream, not
all tile writers. For each advancing B arrival, query its A-wait cursor minus
one. Each returned prior A-wait occurrence must have before-B-arrival cursor q,
the current B arrival's ordinal. This ensures the wait is between B(q-1) and
B(q), rather than an older wait which happened to precede both. The guarded
pieces must cover **every B contributor's full arrival domain**. Initial B(0)
still needs an actual wait statement; initialization-token handling describes
what releases it, not a fabricated wait.

Separately inspect every A-wait family in these B-contributing participant
streams. Its before-B-arrival cursor is the proposed anchor q. Lookup B(q) and
check that its A-wait cursor is strictly larger than this wait's own ordinal.
This verifies an actual subsequent publication, including repeated waits before
one publication. Check the raw parity of every such wait, not only the last
wait used by the previous paragraph. An unmatched tail or a branch-specific
missing publication remains an unassociated occurrence, never a fictitious B.

Neither direction assigns a hardware generation by itself. All predicates are
interpreted under the original source effective domains and slot membership.

#### Reciprocal ready/free certificate

Consider reciprocal local gates A -> B and B -> A with the same initialization
epoch and count-aligned cohorts. Validate two orientations, independently of
names: (shift_A,shift_B)=(0,-1) or (-1,0). For every covered wait on A require

    parity_A == (before_B_arrival_cursor + shift_A + initial_phase_A) mod 2

over its complete effective domain. Its proposed generation is that cursor plus
shift_A. Validate B waits symmetrically. A nonnegative generation must satisfy
the target cohort's finite count-satisfied predicate. A generation of -1 is
allowed only at anchor zero for the free side. The opposite side's first
publication is gated by this actual initial wait, and all free contributors are
gated by the corresponding ready wait; thus no free completion can overtake the
initialized token before that first wait, subject to the complete intra-pair
ordering check below. This is a source feedback argument, not a parity-only
inference. Generations below -1 are never fabricated.

Do not discard other preceding waits on A or B just because a selected reciprocal
gate already exists. At **each arrival** in either cohort, query the last prior
wait on each of these two addressed channels, associate it through the candidate
wait assignments, and retain release-to-arrival edges. Each cohort-completion
node depends on every contributor arrival. A zero wait cursor means no prior
wait; a positive cursor whose source occurrence cannot be uniquely located is a
local incomplete relation. Last-wait summaries cover earlier waits because the
before-peer-arrival anchor is a nondecreasing source prefix; every earlier wait's
parity and association has already been checked individually.

All such edges keep their finite source-domain guards. The interpreted source
generation must be no later than the target arrival ordinal. Strictly earlier
generations are induction prerequisites; same-generation edges form a two-node
completion graph for this addressed pair. Check that no active self edge and no
mutually active A-to-B/B-to-A cycle exists. Mutual activity is tested at the
**same** symbolic ordinal and retained parameters, not by combining edges from
disjoint branch/ordinal domains. Graph predicates carry their finite supports,
including the shared initialization epoch and CTA/coherent parameters. Physical
thread coordinates of distinct contributor cells are independent endpoints:
their disjoint participant ranges must NOT be conjoined as one thread predicate
to erase a cross-role cycle. Local temporal axes are replaced by their ordinal
maps before graph composition; only genuinely shared parameters remain.
These supports include q=0. The initialized generation -1 has a token but no arrival node;
the preceding wait statement's other A/B prerequisites still constrain later
publications. Unsupported future-generation or unresolved guarded edges remain
unassociated, never omitted to make a graph acyclic.

This detects, for example, the source order
`wait A(0); arrive B; wait B(1); arrive A`: although the selected reciprocal
gates fit their parities, the retained prior A wait creates a same-generation
A-completion-to-A-arrival cycle. The implementation records that the proposed
association is not established; it does not diagnose the kernel as erroneous.

Other named/addressed protocols remain explicit external prerequisites in this
memory-pair checkpoint. Establishing an internally consistent memory association
does not assert whole-program reachability. Later closure must consume those
prerequisites; they cannot silently disappear at projection.

Require every arrival contribution stream in both cohorts to be covered by the
reciprocal gate. Count-alignment diagnostics or an omitted contributor prevent
this certificate; they do not delete unrelated source results. Other compatible
gate chains may exist (the frozen sources have cross-slot and K/V predecessors).
Try all local candidates and retain only complete certificates. If two accepted
certificates give the same original wait different generation expressions on an
overlapping domain, keep that occurrence unassociated rather than select by
iteration order. Multiple equivalent certificates are not an ambiguity.

A successful result stores the original wait family, addressed cohort,
symbolic generation expression, original effective domain, and certificate
identities. The initialized-token predicate is generation == -1. It does not
claim TMA transaction bytes are complete, nor create a tile completion edge;
those are D3 responsibilities. Establishment of a cohort's progression and
association of every observation are separately recorded. Extra observer waits
outside the contributing protocol remain explicit unassociated occurrences.

#### One-shot barrier and expression boundary

When every contribution stream has exactly one arrival per initialization epoch,
the cohort is count-aligned and no later arrival is possible, a wait whose raw
parity equals the initialization phase has only generation zero as its release
candidate. This covers Q publication without inventing a reciprocal peer. This
is a unique release-generation association, **not a reachability claim**: a
one-shot self-wait can still precede its own arrival. Its source order is retained
for subsequent dependency closure. Initialization phase zero comes from the
already interpreted pinned declaration semantics, not a default for an unknown
initialization or reinitialization mechanism.
Opposite-parity waits are not assigned to generation zero: they could observe
the initial state. Keep them unassociated unless a separate feedback certificate
establishes their position.

Use original operands, not only captured/simplified parity. Reuse the central
binding resolver and finite-width checks. For parity-specific bitwise XOR,
support only safely established 0/1 integer operands and convert it to an exact
Boolean/parity equivalent after validating the original operands. Arbitrary
bitwise arithmetic, unresolved content or missing control facts remain local
expression gaps. This is not a second general expression interpreter.

#### Memory progression validation and scope

Tests must include three-slot GEMM and both two-slot GQA K/V pairs, both GQA
consumers, one-shot Q, repeated waits with one publication, extra ungated
contribution, earlier wrong-parity wait followed by a correct wait, missing
initial gate, nonexistent tail publication, distinct initialization epochs,
same names with different identities, coherent branch pieces and nonzero loop
origins. Include equivalent and conflicting counterpart candidates, changed
parity after a full wrap, and a billion-round symbolic-size check. Compare
small finite protocols with a test-only explicit reference. Frozen GQA named
barriers remain visible but unresolved by this memory-specific checkpoint.
Include the single-stream initial-cycle counterexample above, a legitimate
single-stream ready/free protocol, a one-shot self-wait whose unique generation
must not imply reachability, and mutually exclusive guarded edges that do not
constitute an actual same-ordinal cycle.
Also test a cycle across disjoint physical participant cells, whose disjoint
thread ranges must not be mistaken for mutually exclusive coherent execution.

Implementation and independent review must report separately: established memory
cohorts, associated memory waits, initialized tokens, and unassociated events.
Run the complete 640-test parser regression plus new tests. Do not change
Program/analyze or production timings in this checkpoint; do not call all of
D2 complete until named progression and D3 obligations are handled.

### 5.3 Named progression (detailed plan approved; implementation in progress)

The revised detailed design is in `middle-ir-named-progression-plan.md` and has
passed independent plan review. The named-barrier finite feedback remains a
separate implementation/validation gate. Its
release ordinal is first resolved to an actual blocking source occurrence, then
to that occurrence's arrival ordinal. A two-layer graph must include all cohort
contributors and distinguish no-overtake from seeded progress. Constant shifts,
source-domain boundaries and pending tail support must be explicit. Completion
of section 5.2 did not approve a named-barrier implementation; the subsequent
review explicitly covered shifted-domain composition, unavailable blocking
releases, jointly checked dependency closures, and retained external effects.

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

## 9. Memory-generation candidate review findings

The isolated section 5.2 candidate now reuses central expression expansion,
including validation of original load indices and predicates before known-input
or private-scalar substitution. Reciprocal matching independently checks both
cohorts' arrival-count alignment, including a single-round protocol whose free
wait only observes the initial token. These two code-review findings have been
addressed and statically re-reviewed; new regression cases cover both.

A further review found that an unmatched extra tail observer incorrectly
discarded established progression. The candidate now retains certified existing
relations while leaving that observer unassociated, but only when all candidate
publication images are provably absent over the observer's entire domain.
Partial coverage and ambiguous membership are not treated as absence. Internal
source-order checking still requires an association if a real arrival depends
on that wait. Independent static re-review approved this correction; its
execution remains pending. A regression explicitly places an actual arrival
after the unassociated tail wait to check that it cannot be ignored.

Additional tests cover nonzero origins, initialization inside an outer loop,
same printed barrier names in separate scopes, parity changes after a full
wrap, and equivalent counterpart certificates sharing a wait assignment. A
test-only explicit two-role executor records the generation observed from
physical barrier parity/state transitions, independently of the symbolic
cursor equations. Its three pure-Python fixtures executed locally and recorded
14, 16 and 18 observations respectively; the comparison with the TileLang-based
matcher has not run. Local Python syntax checks passed; this is not functional
acceptance. Dedicated tests now cover conflicting/equivalent candidate
consolidation in both traversal orders, preservation of unrelated certificates,
prologue/body/epilogue families against a single peer loop in both directions,
and publications split by a coherent CTA condition. Consolidation was extracted
without changing its algorithm so the conflict rule can be tested independently
of candidate discovery. These tests are pending TileLang execution and final
independent review; their presence does not establish the expected behavior.
Static re-review found no new mandatory correction in the consolidation and
split-family tests. A further three-role reference fixture accumulates both
consumers' partial arrival counts before flipping the free barrier's parity,
and deliberately delays one consumer. Its pure-Python execution completed
locally; comparison against the corresponding two-slot, seven-round TIR fixture
remains pending. This checks the count semantics needed by GQA's two consumers,
not completion of the frozen GQA kernel or its numerical acceptance.
The latest configured SSH retry returned a target SSH connection timeout from
JumpServer. No new remote test process was started. The last verified parser
regression remains the 640-test section 5.1 run above. Do not commit or integrate
this candidate until the full regression and independent code review pass.
The local interpreter has neither `tilelang` nor `tvm` installed. The configured
remote connection must be restored before the required functional regression
can run; no alternate host, fabricated environment result, or skipped test is
being substituted for that validation.

## 10. Memory-generation validation checkpoint

After the configured connection recovered, the first real run passed 40 tests
and exposed one malformed test fixture: two sibling physical thread-launch
scopes prevented participant partitioning. The same-name isolation fixture was
corrected to put two distinct allocation scopes inside one physical thread
scope. No production parsing rule was weakened or changed for that fixture.

The clean candidate `/tmp/sync-generations-r3.hJM43M` passed **681 parser
regression tests in 136.00 seconds, with no skips**: all previous 640 tests and
41 new memory-generation tests. Frozen GEMM has three memory progression
certificates and six associated wait families; frozen GQA has 18 associated
memory-wait families, including one-shot Q, K/V ready/free relations and both
consumers. Its named waits remain external prerequisites. GELU and Sum have no
invented memory-barrier associations.

Independent final review passed **57 tests in 29.07 seconds**, covering the new
suite and central conditional-domain expansion. A further 15 randomized real
TIR protocols (one to three consumers, one to four slots, nonzero origins,
repeated waits and one-shot boundaries) matched 237 observations from an
independent physical-parity/count executor. Review found no remaining blocker
for section 5.2. Source files in the tested remote candidate matched the local
isolated candidate by SHA-256 before integration.

The implementation adds memory-generation contracts and a matcher consuming
the existing scoped streams, ordinal maps and central expression resolver.
Unassociated observations remain visible independently of established cohort
relations. No global admission flag, extra source work, Program/analyze change
or production timing change is part of this checkpoint.

This is **not** completion of barrier dependency closure or the overall goal.
Named-barrier progression, asynchronous completion/handoff, production cutover,
old-mechanism retirement and four-example numerical/report acceptance remain.
