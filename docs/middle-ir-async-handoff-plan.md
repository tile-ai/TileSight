# Asynchronous Completion and Addressed Tile Handoff

Baseline: `df5871e`. Status: D3a design approved by independent review;
shared arithmetic extraction and queue-prefix interpretation passed regression
and independent code review. Per-cell completion cuts, source-group relations
and factored collective-owner requirements are implemented and reviewed.
Original TMA transaction identity and payload facts are also implemented and
reviewed, followed by source-bounded generation associations and whole-source
relational byte obligations. Transaction completion observation and addressed
handoff remain open.
This is D3 of `middle-ir-addressed-synchronization-plan.md`. The source tree,
participant cells, addressed memory/named associations and unique operation
owners are inputs, not new parsers or alternative production paths.

## 1. Pinned implementation evidence

The configured TileLang 0.1.12 source was inspected on tileops-jp:

- `tilelang/cuda/intrinsics/macro/wgmma_macro_generator.py:282-357`:
  one `wgmma`/`wgmma_rs` tile call emits its atoms, one commit, then an internal
  wait only when `wg_wait >= 0`. Operand fences appear separately.
  SHA-256: `82b233901d70cb342dfe09eb98ca9045e304efcdb253e4b47869257acd8d83c5`.
- `src/tl_templates/cuda/intrin.h:66-71`: `warpgroup_wait<N>` and
  `wait_wgmma<N>` both delegate to `cute::warpgroup_wait<N>`.
  SHA-256: `88a8b7ec73c833f94bde974932a515b715138ed155c9702b2d2cb3c02b1203ec`.
- `src/cuda/op/copy.cc:2030-2105`: a TMA store commits a bulk group; a
  non-user-managed copy also inserts its wait. A user-managed TMA load emits
  expected bytes and optionally an arrival, and does not implicitly wait.
- `copy.cc:48-92`: transaction bytes use the shared tensor's payload element
  bits, with unpacked FP4 explicitly counted as a packed 4-bit payload.
  Bytes are `ceil(elements * payload_bits / 8)`, not always allocation bytes.
- `tilelang/language/builtin.py:371-387`: a TMA store wait with `read=True`
  guarantees source-read completion only. It does not establish destination
  write completion. This must not inherit WGMMA's completion interpretation.

No device-IR reverse attribution or GPU execution is required for this step.
The final four-example gate still requires actual model/joint report runs.

## 2. Queue identity and source order

Use `(physical launch scope, issuing participant cell, mechanism)` as the
source queue key. Cell references to one collective tile call do not create
extra operation owners or extra work. They are merged only when their source
occurrence and symbolic group relationship agree.
Before marking a collective owner's operation complete, join references over
its entire original participating domain. Every required cell must provide a
compatible completion relation for the same dynamic commit/owner occurrence;
a wait observed in one cell cannot complete the whole owner. Preserve both the
per-cell relations and the join coverage. A missing cell or an uninterpreted
dynamic-group correspondence is a local owner-completion gap, not a smaller
participant count or a second work owner.

WGMMA, cp.async and TMA-store groups are distinct mechanisms. TMA-load
transactions use addressed mbarrier generations, not a WGMMA queue.
The first queue consumer covers the WGMMA mechanism already decoded by D1.
Other retained mechanisms stay explicit until their own completion semantics
are implemented; a store read-wait must never be relabeled full completion.

Use the existing RecursiveNode tree and SyncEffect order within each leaf:
sequence composes prefixes, coherent alternatives retain their conditions,
temporal loops summarize repetitions, and physical participant branches are
independent queues. Do not reconstruct order from a globally sorted effect list.
An implicit tile commit followed by its internal wait is two ordered endpoints
of one source operation. Explicit empty commits consume a group ordinal.
Ordinary blocks and temporal loops do not reset a queue. Its lifetime is the
physical launch and actual issuing participant domain, qualified by mechanism.

## 3. Symbolic completion frontier

Number committed groups from zero. Let C be the number of commits before an
endpoint, and D the exclusive prefix of groups whose completion is guaranteed.

```text
commit:   C' = C + 1, D' = D
wait(N):  C' = C,     D' = max(D, max(0, C - N))
fence:    C' = C,     D' = D
```

This is a guaranteed prefix, not a prediction of actual completion time.
Spontaneous hardware progress is not invented. Prior waits cannot be undone:
`commit A; wait(0); wait(1)` still guarantees A, while
`commit A; commit B; wait(1)` guarantees A but not B.

Retain the wait sources responsible for the prefix. A numerical maximum alone
is insufficient for emitting dependencies or attributing completion.
An empty commit remains in C even though it introduces no tile work.
At each wait, retain both D_before and D_after. Only the half-open ordinal
interval `[D_before, D_after)` is newly guaranteed by this wait. Earlier
guarantees keep their original observers; a later equal/weaker wait must not
move completion to a later source position or serially recharge that work.
Downstream endpoints consume the accumulated source-qualified cuts, not a
replacement edge to whichever wait happens to be last in the syntax.

N is resolved from the original expression with existing finite-width/domain
checks. The WGMMA slice accepts compile-time integer N in 0..7. An internal
`wg_wait < 0` means that lowering emits no wait, not a negative-limit drain.
Dynamic, out-of-range or uninterpreted limits preserve the endpoint and a local diagnostic;
they are not guessed as zero or used to admit a larger queue.

### Bounded symbolic implementation

Reuse the existing count and occurrence-inverse arithmetic. Extract shared
pure arithmetic/folding helpers only where needed; do not manufacture fake
barrier identities for queue events and do not create a second expression
interpreter. Existing addressed-stream schemas and results remain unchanged.

The shared implementation seams are deliberately limited:

1. Extract the pure `sync_streams._count(terms, fixed, prefix)` integration into
   a shared ordinal-arithmetic helper. It consumes effective domains, optional
   selector visits and original axes; neither barriers nor queue mechanisms
   belong in that arithmetic. Keep an adapter at the existing call site.
2. Extract the occurrence-inverse arithmetic behind `build_sync_ordinal_map`:
   checked rank expression/bound, original effective domain, selector and epoch
   axes in; exact coordinate substitutions, image, bounds and diagnostics out.
   Existing ownership/channel validation stays in the synchronization wrapper,
   which still returns the same `SyncOrdinalMap`. A queue wrapper validates its
   own queue/family ownership before using the shared inverse. It also validates
   original-axis identity for selectors/epochs, matching effective selector
   bounds and positive periods. Its query ordinal is a fresh signed-int64 Var,
   never an original source, participant or epoch coordinate.
3. Factor only the recursive sequence/branch/loop prefix-composition skeleton
   where duplication would otherwise occur. Event construction, channel keys,
   synthetic release counting and lifetime policies remain consumer callbacks.
   Addressed streams keep their public records; queue streams use explicit
   queue records, never a fabricated SyncDeclaration.

Queue channels are commits and waits partitioned by interpreted constant N.
The summary retains commit_count, each wait family's occurrence_count, and
the guarded commit/wait prefixes before every endpoint. Sequence adds prefixes,
loops repeat them symbolically, and branches compose guarded alternatives
through the same count fold.
Each original commit/wait/fence, addressed synchronization endpoint and
operation boundary retains the required before-channel cursors. Wait-family
ordinals count waits, not commits. At a receiving endpoint with preceding wait
count r, locate wait r-1 through that channel's exact inverse and evaluate that
source's commit cursor C. At a wait itself, its own wait increment is absent
from the before-state. Effect indices preserve implicit commit-before-wait.
Never invert C to locate a wait: consecutive waits can have the same C but
different occurrence ordinals.
The source-conditioned union must cover the queried preceding occurrence;
missing or ambiguous pieces remain local records, not implicit zero counts.

Shared-helper extraction is independently tested against all 734 existing
tests before queue interpretation is accepted. This does not replace or redesign
the recursive scalar/region interpreter.

For a fixed N, C at successive occurrences of that wait family is monotonic.
Consequently its last preceding occurrence supplies its strongest completion
cut. The incoming frontier is the maximum of these guarded, source-qualified
cuts and the scope's incoming state. Keep different N values and mutually
exclusive coherent cases separate until their guarded union is composed.

Locate last occurrences using recursive prefixes and exact ordinal inverses,
including prologue, loop-body and epilogue pieces. No enumeration of loop rounds,
CTAs, threads or outstanding group instances is permitted in production.
Do not substitute an independent maximum of C and N when they are correlated.
For a constant repeated body, a symbolic summary may equivalently compose
`(C,D) -> (C+c, max(D,C+r))`; iteration-dependent cases must retain their exact
guarded occurrence domains rather than applying this constant-body formula.

## 4. Central output contracts

Maintain schemas in `semantics/contracts.py` and interpretation modules under
`semantics/dependencies/`.

- Queue identity: launch scope, mechanism and participant reference.
- Group family: original commit effect, domain, symbolic ordinal and unique
  work-owner references; an empty owner set is an explicit empty group.
- Queue endpoint: original effect/operation boundary and before-commit cursor.
- Completion cut: queue, observing wait, symbolic exclusive completed prefix,
  previous prefix, applicability condition, completion kind and original source
  coordinates.
- Completion association: group/owner occurrence and the observing wait or
  subsequent endpoint, with exact finite ordinal/iteration relation; an owner
  join separately records full original participant coverage.
- Transaction obligation: addressed barrier generation, original copy owner,
  expected/completed payload bytes, issuer domain and original access regions.
- Handoff relation: source/target operation endpoints, participant domains,
  addressed storage region and original temporal-coordinate equation.

Retain original inventories and unresolved facts alongside established
relations. There is no global completeness/admission flag and no new cost.

## 5. Addressed transactions and data handoff

Bind TMA expectations and copy completions through source-order boundaries and
established wait generations; a per-slot arrival cursor alone is not sufficient.
Multiple copies may contribute bytes to one generation. Expected transaction
bytes are not arrival counts. Implicit TMA expectations use the actual elected
issuer domain, not participant reference cells or all producer threads.
Explicit expect instructions use their own execution domain and byte-add
semantics. Deduplicate references to one original issued copy, not distinct
copy operations. See `middle-ir-transaction-handoff-plan.md` for the next
bounded implementation and review sequence.

Apply the pinned payload conversion rule to interpreted destination regions and
dtype metadata. Explicit expect-byte operands remain separate obligations.
Descriptor/cluster/multicast semantics lacking an interpretation stay recorded;
they cannot disappear into a scalar byte total. A completed arrival count alone
does not imply completion while attached transaction obligations remain open.

Compose typed endpoints:

```text
copy issue/completion -> transaction obligation -> ready wait release
group issue/commit -> applicable group wait -> free-slot arrival
addressed ready/free generation -> receiving role's subsequent tile operations
```

Use participant transfer summaries and original regions to connect RAW,
physical WAR and WAW. Async source reads remain live until their appropriate
read-completion endpoint. Output writes become available only at the applicable
completion endpoint. A fence expresses its particular ordering boundary, not
a queue drain. Preserve source/target coordinates for periodic or boundary
projection; do not force all finite prologue/tail edges into a periodic edge.

The recursive state and addressed cohort choose communicating operation
families; region intersection selects overlapping tile data. Do not restore
global candidate-writer/shadow searches, compare printed buffer names, or impose
a serial order merely because one role appears earlier in the syntax tree.

## 6. Frozen example expectations

The actual GQA inventory has eight WGMMA commit families and eight wait
families (six wait(0), two wait(1)). Each consumer issues 128 dynamic groups:
prologue QK at ordinal 0; body round k in 1..63 has QK at 2k-1 and previous-PV
at 2k; the final PV has ordinal 127.

At body wait(1), C=2k+1 and the guaranteed exclusive cut is 2k: QK is complete
but that round's previous-PV group is not yet guaranteed complete. The later
wait(0) advances the cut to 2k+1. This is the essential softmax/PV overlap to
preserve when wiring the downstream Program.

GEMM has 128 groups per consumer and a wait(0) before each free-slot arrival.
GELU and Sum must not acquire fictitious asynchronous queues or transactions.
For ordinary FP16 payloads, the expected transaction totals are 16,384 bytes
per GEMM A/B copy, 8,192 per GQA half-Q copy and 16,384 per GQA K/V copy.
Two half-Q copies share Q's one-shot barrier generation without merging owners.
These byte checks do not imply a second charge to workload or memory timing.

## 7. Implementation and review gates

1. **D3a — group ordinals and completion cuts.** Review this design, then
   implement shared arithmetic reuse, recursive queue prefixes, source-qualified
   cuts and group-to-wait associations. Independently review code and run the
   prior 734 parser tests plus new queue tests before committing.
2. **D3b — transactions and addressed handoff.** Elaborate the concrete region/
   endpoint projection against the completed D3a contracts; obtain a separate
   detailed plan review before implementation. Validate byte obligations,
   read/write completion, physical reuse and source attribution; independently
   review and commit.
3. **Production cutover.** Review the single Program/analyze and report wiring,
   retire replaced production mechanisms, and run all four frozen examples.
   D3 success alone is not final numerical/report acceptance.

D3a tests include wait(0/1), a wait with fewer than N groups, an earlier drain,
consecutive waits, empty commits, internal waits, split source families,
nonzero loop origins, nested loops, coherent alternatives and independent
participant/mechanism queues. Test-only concrete execution provides an
independent group-list oracle; billion-round production cases stay symbolic.
Assert frozen GQA's exact cuts and GEMM's per-round drain, not only success.

D3b tests include multiple copies per barrier generation, transaction-byte versus
arrival-count accounting, payload conversion, initial free tokens, overlapping
and disjoint regions, asynchronous source lifetime, RAW/WAR/WAW reuse,
unsupported source records and unchanged work-owner totals.

## 8. Shared-arithmetic checkpoint

The first D3a substep extracts the existing domain count, safe affine arithmetic
and source-occurrence inverse into `dependencies/ordinal_arithmetic.py`.
`OccurrenceTerm` and `OrdinalImage` are central, synchronization-independent
contracts. The addressed-stream wrapper retains ownership, channel and lifetime
validation, including its existing diagnostic names. No queue/barrier identity
is manufactured to invoke the shared arithmetic.

Frozen remote candidate: `/tmp/ordinal-arithmetic-r2.Uzldja`.
The original 734 tests and 15 new arithmetic tests passed together:
**749 passed, no skips, 227.92 seconds**. Independent review passed, with
107 focused tests independently passing in 56.99 seconds. Initial R1 fixture
failures were missing `IfThenElse` else arguments in two new tests; these were
corrected without changing the arithmetic. Final local formatting removes only
trailing empty lines from two extracted modules.

This checkpoint establishes shared arithmetic without a second interpreter.
It does not yet establish WGMMA completion cuts, collective-owner joins,
transaction handoff or four-example end-to-end acceptance.

## 9. Queue-prefix checkpoint

`occurrence_fold.py` now owns the single recursive sequence/branch/loop prefix
composition, extracted without changing addressed-stream semantics.
`queue_streams.py` supplies WGMMA channels and endpoint construction:

- Commits, including explicit empty commits, advance the group channel.
- Each wait source family has an independent occurrence channel; its prefix
  is not inferred from the number of preceding commits.
- Each original effect and operation issue boundary retains before-cursors.
- Physical participant cells have independent queues; ordinary blocks and
  loops do not introduce queue epochs.
- Wait limits are checked on original operands. Unknown/unsupported limits
  retain the wait endpoint, its occurrence count and a diagnostic. They do not
  become zero-limit waits or establish operation completion.
- Queue inverse lookup validates ownership and known channel prefixes before
  calling the shared arithmetic, without constructing a barrier declaration.

Frozen remote candidate: `/tmp/queue-streams-r1.yao3Do`.
The new 19-test queue suite passed in 19.92 seconds; independent code review
passed with 82 focused tests in 67.99 seconds. Independent probes additionally
checked unsafe original wait expressions, segmented prologue/body/epilogue
waits, nonzero origins and same-source conditional pieces.
Complete parser regression passed: **768 passed, no skips, 199.93 seconds**.

Frozen GEMM has one consumer queue and GQA has two; each queue has 128 committed
groups. GQA's body wait(1) has the expected before-commit cursor `2*k+1`.
GELU and Sum receive no fictitious WGMMA queue. These checks establish source
ordinals, not completion frontiers, collective joins or final work/latency.

## 10. Source-qualified completion checkpoint

`queue_completion.py` consumes the existing queue streams; it does not walk the
statement tree again. Each wait retains the preceding completion witnesses,
the guaranteed prefix before and after the wait, and the exact original commit
groups newly covered by that wait. A subsequent equal or weaker wait does not
replace the earlier observer. Unknown preceding wait limits preserve known
lower bounds and diagnostics, without claiming a first-completion attribution.
Fixed-limit fragments of one source wait have separate occurrence channels.

Relations explicitly retain the receiving wait's temporal and coherent domain,
the original source inverse image and the new completion interval. Physical
participation remains in the queue identity. A relation valid inside a branch
or loop is therefore not exported as an unconditional relation outside it.

### Exact finite image partitions

Independent review found two issues during development: omitted explicit target
domains, and an unstable generic proof for seven interleaved commit families.
The latter reproduced as `queue_occurrence_not_covered` for a mathematically
complete image union. R2's full regression recorded **794 passed, 1 failed,
342.47 seconds**; a green focused rerun did not supersede that failure.

The reviewed correction establishes a query-independent finite partition:

- Use every original source family and its already validated injective inverse.
- Count only effective temporal coordinates, not physical participants or
  fixed coherent parameters.
- Require coherent source domains to contain the target domain by actual axis
  identity and bounds; reject a certificate with unhandled image parameters.
- Prove all original images lie inside an integer interval and are pairwise
  disjoint. Their exact cardinalities must sum to that interval's length.
- Retain the original output conditions. The certificate replaces only the
  expensive union proof; the receiving query still must lie in the interval.

The algorithm enumerates finite source families, never dynamic groups or loop
iterations. Missing, duplicate and sparse families or incompatible coherent
domains cannot obtain this certificate. The existing exact guarded lookup
remains available when a certificate is inapplicable.

Frozen candidate: `/tmp/queue-completion-r4.ZHALcA`. Independent code review
passed. The 53-test queue suite passed in **122.68 seconds**; independent
execution passed in **132.65 seconds**, and the two formerly unstable seeds
also passed in an independent concurrent process in **21.88 seconds**.
The complete parser regression (the previous 768 tests plus 34 completion
tests) passed together: **802 passed, no skips, 292.96 seconds**.

Frozen GQA preserves the distinct body cuts `2*k` for wait(1) and `2*k+1` for
wait(0), including original commit coordinates. GEMM retains each round's
drain; GELU and Sum acquire no artificial queue. These are per-cell relations,
not full collective-owner completion, transaction handoff, production wiring
or final numerical/report acceptance.

## 11. Original-owner requirement checkpoint

`dependencies/queue_owners.py` now groups per-cell observer alternatives by the
original operation owner and canonical source coordinates. Each alternative
retains its own wait-return endpoint and local coordinate binders; satisfying
the coordinate condition does not mean the wait has completed.

Required cells cover the owner's effective physical domain, using the complete
participant partition. Separate `partition_gaps` prevent incomplete geometric
coverage from becoming a smaller, apparently complete AND condition. This
does not reject an owner merely because a final dynamic suffix has no observer;
the guarded requirements preserve that distinction.

See `middle-ir-owner-completion-plan.md` for the approved design, synthetic
multi-cell cases and independent code review. Work ownership, queue semantics
and timing are unchanged. No TMA byte closure or Program/report integration is
claimed by this checkpoint.

The complete parser regression passed in `/tmp/queue-owners-r3.Q31CbI`:
**822 passed, no skips, 341.86 seconds**.

## 12. Original transaction fact checkpoint

Slice A of `middle-ir-transaction-handoff-plan.md` preserves original copy
identity, pairs implicit expect/completion endpoints and interprets payload
bytes independently of arrival counts. Explicit expectations retain their
own execution multiplicity. No generation is assigned by this fact layer.

Independent code review passed. The complete regression in
`/tmp/transactions-r3.09gnx6` passed **851 tests, no skips, in 313.80 seconds**.
The focused 29-test suite separately passed in 14.30 seconds and in an
independent 18.67-second run. FP4 conversion is tested as a pure payload rule,
not as a kernel capture unsupported by the installed FFI.

## 13. Transaction-generation reference checkpoint

Slice B1 associates original issue/expect references with guarded barrier
generations using the existing arrival inverses and wait-return relations.
It does not invert a nonadvancing transaction cursor or interpret an implicit
completion effect's source position as a physical completion time.

Partial source domains remain explicit: a known prefix survives an
unassociated final suffix. Multiple participant references retain one original
copy identity, without duplicating its payload. Whole-copy issuer coverage,
byte-obligation collection and asynchronous completion remain separate work.

Independent code review passed. The complete parser regression in
`/tmp/transaction-generations-r3.ns63QU` passed **874 tests, no skips, in
339.20 seconds**. The focused 23-test suite passed in 25.81 seconds and in an
independent 20.38-second run. See `middle-ir-transaction-generation-plan.md`
for source-coordinate tests and the reviewed association boundary.

## 14. Whole-source byte-obligation checkpoint

Slice B2 joins B1 references over the original possible-issuer support.
It does not elect again within participant cells or duplicate payloads across
alternative witnesses. Each original source has one association and one
ledger row per obligation kind. Explicit expected-byte additions remain
separate from implicit copy pairs.

Known alternatives are unioned before cell coverage is intersected. Only
established incompatible generations contribute conflicts; a missing-knowledge
reference is not negative evidence. Original source conditions, initialization
epochs, residual regions and diagnostics remain present.

Independent code review passed. The full regression in
`/tmp/transaction-obligations-r2.d1zdwL` passed **901 tests, no skips, in
410.44 seconds**. The focused 27-test suite passed in 76.06 seconds, and
independently in 75.08 seconds; an additional 56-coordinate independent probe
passed. See `middle-ir-transaction-obligations-plan.md`.

The ledger describes obligations per original dynamic source instance.
It does not sum all generations, observe actual byte completion, establish
protocol reachability or complete Program/report acceptance.
