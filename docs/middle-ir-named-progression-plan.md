# Symbolic Named-Barrier Progression

Baseline: `ad3ecea`. Status: revised plan independently approved for
implementation. This is section 5.3 of `middle-ir-generation-progress-plan.md`,
not completion of asynchronous handoff or production cutover.

## 1. Scope and authority

Consume the existing recursive synchronization streams, participant cells,
address identities, original operands, finite domains and count-qualified
cohorts. Do not parse statements again, infer peers from printed names, enumerate
loop iterations, or turn an unsupported association into a whole-kernel guard.

Named `arrive_wait` has two ordered endpoints: its own arrival, then its blocking
release. A release observes the generation containing that arrival; it does not
precede its own arrival. Nonblocking `arrive` has no release endpoint. Counts
alone do not establish that each participant's ordinal q belongs to physical
generation q: the association must retain source control preventing overtake.

Memory-barrier matching remains unchanged. Memory waits, transactions and
asynchronous group waits stay explicit external prerequisites here. This pass
does not certify kernel-wide liveness, transaction completion or tile completion.
Retain the original `SyncInventory` and effect/tree identities in the output:
group waits and some fences are not addressed `SyncEventFamily` rows. Filtering
the family list alone must not erase these effects before D3 consumes them.

## 2. Shared occurrence lookup, not a second resolver

Extract the reviewed occurrence frame/index machinery from `sync_generations.py`
into a shared `sync_occurrences.py` module. Preserve source-expression expansion,
finite-width checks, epoch identity, coherent parameter bounds, guarded images,
partial-coverage diagnostics and the distinction between physical participants
and shared parameters. Existing memory tests must remain unchanged.

Frames are keyed by original family and channel. The optional `release` channel
for a named `arrive_wait` uses `build_sync_ordinal_map(..., channel='release')`;
its inverse is not the arrival inverse. An initial nonblocking arrival changes
arrival ordinals but not release ordinals. Index a blocking named family under
both channels without duplicating the source operation or its work.

The memory consumer can keep its existing restricted parity interpretation.
Named matching adds no parity interpreter or general expression evaluator.

## 3. Source-precondition extraction

For each named cohort B, each contributing participant cell and each arrival
family, construct its arrival frame with target ordinal q. For each named
cohort A in the same declared scope/epoch:

1. Read the original before-release cursor r for A at this B arrival.
2. Where r > 0, locate release occurrence r - 1 in that participant stream.
3. Use that occurrence's release inverse to reconstruct original coordinates,
   then evaluate its **arrival** rank g in those coordinates.
4. Retain the guarded source relation `complete_A(g) -> arrival_B_cell(q)`.

All relevant preceding named releases are retained, including same-cohort
releases. A blocking arrival's own release is not included in its before-cursor.
No previous release is a boundary fact, not an invented release at ordinal -1.
The usual count support and pending tail remain attached to original cohorts.

Source relations contain original family references, cohort identities,
symbolic source/target generation expressions and finite applicability domains.
They are not yet TileSight dependencies. A diagnostic retains the source
occurrence and missing interpretation; successful independent relations survive.

Keep a blocking endpoint's source-execution domain separate from its cohort's
count-satisfied domain. If an actual `arrive_wait` names a pending or otherwise
non-count-satisfied generation, its release is unavailable; retain that endpoint
and a diagnostic. A subsequent arrival that requires this release cannot gain a
progression certificate by intersecting the edge with `count_satisfied` and
silently deleting the unsupported part. A wholly unrelated protocol may still
be established. A terminal nonblocking pending arrival has no such release
obligation and remains a legitimate pending contribution.

## 4. Two-layer progression model

Represent arrival endpoints `A[B, cell](q)` separately from count-completion
endpoints `C[B](q)`. The former contribute to the latter only where the existing
cohort count-satisfaction predicate holds. Pending tail contributions have
arrival endpoints but no invented completion or release.

For the initial supported symbolic composition, express source preconditions as
`C[A](q - d) -> A[B, cell](q)` with a safely resolved constant d >= 0. Preserve
the full applicability predicate. A negative, nonconstant or uninterpreted
distance remains a local gap; do not erase it to make the graph acyclic.

### 4.1 Prevent a participant from entering the next generation too early

For every actual arrival family and q > 0, establish a source-control path:

```text
C[B](q - 1) -> A[B, cell](q)
```

A direct previous same-barrier release is sufficient. For a nonblocking
participant, the path may pass through other named cohorts. Every contributor
must satisfy this condition; one fast contributor cannot be ignored. A path
through C[A] is usable only on A's count-satisfied finite support.

Compute exact distance-one reachability on the finite cohort/shift graph. Since
all supported distances are nonnegative, only cumulative shifts 0 and 1 can
contribute to this query. Bound the search by these finite symbolic states, not
by trip counts; retain guards along each path and prove their union covers the
target arrival domain. A candidate route through one contributing arrival can
establish a precedence into its cohort completion, but every contributor's own
no-overtake obligation still needs coverage.

Every path state carries its accumulated generation shift. Substitute that
state's actual `q - shift` into each edge guard, intermediate cohort
`count_satisfied`/support predicate and source-coordinate expression before
composition. Never evaluate every node at the final target q. For example,
the final GQA C1 contribution at q=64 may depend on the existing C2 completion
at q=63; C2(64) is neither required nor invented. This shifted-domain check is
distinct from the unavailable-blocking-endpoint diagnostic above: a real
precondition cannot be dropped merely because its release is unavailable.

### 4.2 Initial and subsequent progress

Count alignment and no-overtake do not make the first release reachable. Include
**all** source-precondition edges from section 3. At a common generation q,
check that the zero-distance completion dependency graph has no simultaneously
active directed cycle; positive-distance prerequisites refer to earlier
generations. Generation zero is seeded by arrivals with no earlier named
release prerequisite, not by inventing negative generations.

Cycle conditions retain finite supports, including q=0. Conjoin only truly
shared epoch/CTA/coherent parameters. Distinct participant thread coordinates
must not erase a cross-role cycle. Conversely, edges from mutually exclusive
coherent branches do not constitute a cycle. Other synchronization mechanisms
remain external prerequisites rather than being declared already satisfied.

The certificate establishes named-control progression relative to those external
prerequisites. It is not a claim that an actual GPU kernel always terminates.

### 4.3 Certificate closure and count alignment

A certificate covers a finite named subgraph closed under all named source
preconditions and the named completion nodes used by its no-overtake witnesses.
Every used cohort must independently satisfy its count-alignment predicate over
its complete effective shared-parameter domain, including initial generations;
one certified target does not make its supporting cohorts valid automatically.
Jointly check source interpretation, count/support requirements, no-overtake and
initial/interior progress for every member of this closure. Never use an
unclosed or misaligned completion node to certify another node.

Retain independently closed relations outside a failed dependency closure. Do
not reject the whole kernel or every named cohort simply because one component
has a missing rule. Nor may a failed prerequisite be reclassified as an external
already-satisfied named release; only the separately preserved non-named
synchronization mechanisms are deferred to their own D3 interpretation.

## 5. Expected frozen GQA relations

The source protocol should yield, without kernel-name special cases:

```text
C1(q).release -> consumer0.C2(q).arrival
C2(q).release -> consumer1.C1(q + 1).arrival
consumer0.C1(q).release -> consumer0.C1(q + 1).arrival
consumer1.C2(q).release -> consumer1.C2(q + 1).arrival
```

Consumer1's prime C1 arrival and consumer0's first blocking C1 arrival seed
C1(0). C1 has 64 complete generations and one final pending 128-thread
contribution; C2 has 64 complete generations. Retain the pending contribution
without inventing a 65th release. WGMMA wait(1)/wait(0) still belongs to D3.

A read-only probe of the frozen GQA on the validated baseline confirmed the
source counts: named ID 1 has target 256, 64 blocking arrivals from threads
[0,128), and 65 nonblocking arrivals from [128,256), including the prime.
Named ID 2 has target 256 and 64 arrivals from each group, with [128,256)
blocking. These are input facts, not a completed progression or latency result.

GEMM, GELU and Sum must not acquire named generations absent from their actual
inventories. Public report and Program/analyze wiring are not changed here.

## 6. Contracts, diagnostics and tests

Keep named source-precondition records, generation associations and progression
certificates separate from raw count candidates. Preserve original identities,
participant cells, domains, external prerequisites, pending support and local
diagnostics. Do not mutate `generation_established` on raw candidates or add a
global admission flag. Central contracts remain the sole schema authority.

Required validation:

- Ordinary all-participant blocking sync, including a single generation.
- Frozen GQA prime/body/tail and both consumer roles, with exact own-arrival
  versus before-release ordinal distinctions.
- A missing prime, same-generation circular prerequisites, and repeated
  nonblocking arrivals without sufficient blocking feedback remain unassociated.
- Source families split across prologue/body/epilogue, nonzero origins, coherent
  branch pieces, multiple IDs, identical printed names, and scoped lifetimes.
- Pending tail contributions do not manufacture completion; partial counts,
  changed target counts and unresolved source relations preserve diagnostics.
- An actual blocking sync in a pending generation followed by another named
  arrival keeps that arrival dependent on an unavailable release. It must not
  be confused with GQA's terminal nonblocking pending contribution.
- Shifted path composition tests the final C1(64) contribution against C2(63),
  with both positive and out-of-support boundary variants.
- A route present for only one contributor is insufficient; mutually exclusive
  coherent paths differ from disjoint physical thread-cell paths.
- A witness borrowing a misaligned or unclosed cohort cannot certify its target;
  an independent valid named component remains available.
- Billion-round inputs retain source/slot-sized output, with no round or CTA
  enumeration in production.
- Test-only event execution maintains current physical named-barrier generation,
  accumulated participant arrivals and blocked program counters. Compare the
  inferred generation of every executed endpoint against that independent state,
  including a delayed participant and randomized supported protocols.

Run all 681 existing parser tests plus the new suite in the clean candidate;
record elapsed time. Independent code review follows implementation and actual
validation before a separate commit. Four-example numerical/report acceptance,
D3 handoff and old-mechanism retirement remain mandatory later stages.

## 7. Shared occurrence implementation checkpoint

The shared frame/index extraction passed **686 parser regression tests in
143.02 seconds, with no skips**, in clean candidate
`/tmp/named-occurrences-r1.67lgh9`. This includes all previous 681 tests and five
new channel-inverse tests. Independent review passed **67 tests in 45.39
seconds**. An additional independently constructed segmented protocol with
interleaved nonblocking arrivals mapped the latest release ordinal 2 to its
actual arrival ordinal 5 while the current arrival ordinal was 7, confirming
that the relation is not a guessed current-rank-minus-one rule.

The memory matcher explicitly keeps its mbarrier-only input scope. Shared
frames are cached by original family identity and channel; named release
indexing creates no additional source work. This checkpoint establishes reusable
source-occurrence lookup only.

## 8. Source-precondition implementation checkpoint

`named_sources.extract_named_sources` consumes the shared occurrence index and
the existing candidate inventory. `NamedReleasePrecondition` preserves the
source blocking family, target arrival family, addressed cohorts, target
ordinal, source generation expression, original applicability domain and a
separate count-support predicate. `NamedBlockingEndpoint` keeps the blocking
operation's full execution domain even when its release is not count-supported.
The original inventory, including non-named mechanisms, remains reachable through
`NamedSourceRelations.candidates`; no statement is parsed again.

The extractor retains every applicable preceding named release, rather than only
the most recent barrier ID. Missing count-qualified source cohorts and failed
occurrence interpretation remain target-local unresolved records, not initial
seeds. Nonnegative constant distances use the existing safe affine arithmetic;
an explicit guard equality may fix the distance for a split source occurrence.
Such a value is derived algebraically and verified under the original guard,
not sampled from loop iterations. Overflowing intermediates cannot disappear
through algebraic cancellation.

The clean candidate `/tmp/named-sources-r8.Ik3kHJ` passed **706 parser regression
tests in 164.82 seconds, with no skips** (the previous 686 plus 20 new tests).
Independent final review passed **25 tests in 31.19 seconds**. Its independent
source-order oracle used 12 random streams with three named IDs and compared
262 preceding-release relations against separately maintained arrival counts
and last-release records; all agreed. An additional 100 small-integer affine
guard cases passed, including unresolved multi-value OR conditions.

Frozen GQA retains the four expected relation types in section 5, including
prologue-to-first-body edges under their exact single-generation guards and
the pending C1(64) contribution's dependency on C2(63). The other three frozen
examples acquire no named relations. A blocking endpoint outside count support
and any subsequent arrival depending on it remain explicit and unresolved.
Source files and central contracts in the tested remote candidate matched the
local isolated candidate by SHA-256 before integration.

This checkpoint does not establish no-overtake, initial progress, a closed named
certificate, asynchronous completion or kernel latency. The finite progression
graph and joint certificate checks in section 4, followed by D3 and production
cutover, remain mandatory. Section 9 records the subsequent named-closure step.

## 9. Named progression implementation checkpoint

`named_generations.resolve_named_generations` now consumes the retained source
relations. For each cohort it builds a finite ancestor closure containing every
named prerequisite, checks count alignment and required release availability,
and checks all simultaneously active zero-distance cycles. Physical participant
coordinates cannot be used to make a cross-role cycle appear mutually exclusive;
coherent parameters remain shared conditions.

Every actual contributing arrival has its own no-overtake obligation. The
backward graph uses only `(cohort, generation shift)` states at shifts zero and
one, with each intervening guard and count-support predicate evaluated at that
state's actual shifted coordinate. The final arrival may be a pending tail;
every intervening completion must be count-supported. A failed dependent closure
does not discard an independently closed ancestor or unrelated component.

Central contracts retain the witnesses, original families, closed cohort sets
and source relations. Raw candidates are not mutated. All resulting generation
assignments are relative to separately preserved non-named prerequisites; this
does not establish asynchronous operation completion or whole-kernel liveness.

Independent code review passed **48 tests in 50.66 seconds**. An additional
independent three-role physical count/blocked-PC executor tested 30 protocols;
the four certified protocols, each under five schedules, matched all 300
observed arrivals without an incorrect generation or blocked termination.
The clean remote candidate `/tmp/named-generations-r2.AeNcfN` passed **734 parser
regression tests in 181.72 seconds, with no skips** (the previous 706 plus 28 new
tests). Tested source and central-contract SHA-256 hashes matched the local
isolated candidate before integration.

Frozen GQA has one joint certificate for both named cohorts and nine associated
arrival families, retaining four blocking families and the final nonblocking
pending contribution. GEMM, GELU and Sum have no invented named associations.

The new suite covers the frozen examples, one/billion-round blocking loops,
two/three/four-role feedback rings, nonzero origins, same-printed-name axes,
coherent alternative orders, missing primes, uncontrolled contributors,
unavailable final completions and misaligned/unclosed supporting cohorts.
The final production/report and numerical acceptance gate remains open.
