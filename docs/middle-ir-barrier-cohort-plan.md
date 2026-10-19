# Symbolic Barrier Cohorts

Baseline: `ee291d6`. Status: D2a independently approved with the boundaries below;
D2b/c require further design review before implementation.
This completes D2 of `middle-ir-addressed-synchronization-plan.md`. D3 still owns
asynchronous operation completion and data handoff. Neither stage replaces the
four-example numerical acceptance gate.

## 1. Single interpretation and output

Consume `SyncInventory` and the existing `ParticipantTransfer`. The recursive
tree determines sequence, alternative domains and temporal nesting. Original
effect identity is `(source, domain identity, effect_index)`; a participant cell
is a reference to an occurrence, not additional work. Do not rerun source
condition interpretation, infer order by flattening the effects tuple, or bind
two loop variables by their printed names.

New central contracts describe:

- A participant contribution: original effect, selected physical box, count and
  counting rule. Thread contributions and elected issuers are distinct.
- A symbolic event family: original effect and axes, selected barrier slot,
  exact execution domain, and per-participant/per-slot occurrence rank. Rank is
  zero-based within the appropriate event stream, not an execution timestamp.
- A cohort relation: barrier identity and slot, arrival-generation coordinate,
  contributing families and restricted source/target coordinate relations.
- A wait relation: wait family, completed cohort or initialized token, and
  source-local interpretation gaps. Transaction obligations remain attached;
  arrival-count closure alone is not completion closure.

Keep these records in `semantics/contracts.py`. Keep interpretation under
`semantics/dependencies/`: contribution arithmetic, structured event summaries,
then cohort matching. No secondary kernel parser or legacy resolver comparison.

## 2. Contribution arithmetic

Reuse the source-boundary physical boxes from participant interpretation. For
`each_participating_thread`, intersect the effect domain with the selected box
and multiply its physical extents. An absent physical binding is not a certified
one-thread launch. Nonrectangular participation remains a local gap.

For TMA elected issuers, preserve absolute thread coordinates. Initially support
the pinned one-dimensional `threadIdx.x` rule only. Let the active interval be
`[a,b)`, and let `q = ceil(scope_threads / 32)`. Count warp indices in
`[floor(a/32), floor((b-1)/32)]` divisible by `q`, one active elected lane each.
The computation uses integer interval arithmetic, not thread enumeration. Empty
intervals contribute zero. The original effect's active domain, not each later
partition fragment, determines election: splitting one active warp into cells
must not elect twice. Assign election to an original-domain issuer identity;
retain its participant set without guessing which active lane was elected.

D2a accepts an elected active set only when represented by one original
rectangular occurrence. If the same source/effect index and physical binding
has multiple boxes with possibly overlapping nonphysical domains, retain a
local gap. This includes `tx != 17`: its two boxes must not elect separately,
and their separate extents are not the source default leader scope. Exact
duplicate references to one occurrence do not create this gap. Explicit
per-thread counts remain per-box facts; later union composition owns their sum.

For explicit arrive, per-thread repetition is real; for duplicated references
to the same original effect, repetition is not real. Deduplicate only identical
occurrence references, never different source calls. Expected count and expected
transaction bytes are independent dimensions. Named-barrier counts come from
their call operands; an omitted count uses the known launch thread population,
not the size of the caller's branch.

## 3. Structured event streams

Build summaries recursively, per identity, slot and participant stream. A leaf
adds its typed effect. Sequence offsets child ranks by preceding child totals.
Thread branches are projected onto the existing physical boxes; disjoint roles
remain concurrent. Coherent alternatives retain disjoint conditions and must
not have their counts added as if both executed. A loop contributes a symbolic
prefix count plus the current iteration's child rank. Scope entry/exit preserves
the same barrier table, so prologue, body and epilogue share ranks.

Use separate arrival and wait streams; expect/transaction events attach to the
local arrival generation and do not advance the arrival counter. A blocking
named sync appears once in its arrival stream and also as a wait endpoint.

First arithmetic vocabulary: constant slots and safely resolved affine ring
slots `(a*k+b) mod m`, with a positive constant modulus and a finite temporal
domain. For one target slot `s`, solve `a*k+b = s (mod m)` by gcd/inverse. Either
there are no visits, or visits are one residue class `r mod p`, where
`p=m/gcd(a,m)`. Count visits in `[lo,hi)` by

```text
floor((hi-1-r)/p) - floor((lo-1-r)/p)
```

The same formula with `hi=k` yields a symbolic prefix. Validate original
finite-width arithmetic before algebraic simplification. A constant slot uses
period one. The period and loop extent are independent: no expansion over all
rounds, threads or CTAs. Enumerating actual barrier-array slots is permitted;
the allocation is already finite metadata. Preserve original loop identities
and domain intervals on every relation.

The first implementation accepts mathematical FloorMod with positive modulus.
TruncMod remains a local gap; a future extension may equate it with FloorMod only
after proving a nonnegative dividend. Prove the entire original slot expression
is within the declared allocation before enumerating slots. An out-of-range or
uninterpreted portion is not silently discarded. Derived symbolic prefix
arithmetic must also fit its chosen widened integer type.

Nested loops compose summaries when the inner stream count is exactly expressible
in the existing scalar vocabulary. Do not flatten unresolved nested control or
invent a constant count. This does not narrow the goal: all frozen GEMM/GQA
protocol families and the existing selector tests must be handled before D2 is
complete. Additional supported forms may be needed after inventory validation.

## 4. Cohort alignment

For a named barrier, group the per-participant arrival streams into cohorts by
their zero-based ordinal. Their disjoint contributions must sum to the target
count over the exact intersecting ordinal ranges. Different source segments
may cover adjacent ordinal ranges. Extra nonblocking arrivals may remain pending
at exit; they are not invented waits and are not automatically kernel errors.

For memory barriers, use the declared per-slot target count and initial phase.
Join disjoint contributor streams by per-slot ordinal; this produces generation
`g=0,1,...`. Repeated source calls in one participant stream advance the ordinal,
whereas several participant cells of the same call form one contribution union.
If this stream-cohort model does not express the observed mixture of elected
and per-thread contributions, retain the unmatched facts with a local gap; do
not force the sum by duplicating or discarding arrivals.

Wait parity is a check on a generation relation, not a unique generation ID.
Derive the candidate generation from the ordered wait stream's slot-visit rank
and boundary state. For the ordinary alternating protocol, the first wait either
targets generation zero or observes the initialized token; subsequent visits
advance in step with parity transitions. Repeated waits on an unchanged phase
may refer to the same completion and must not be forced into the next cohort.
Validate the resulting phase equation over the whole effective domain and retain
any ambiguity as a local gap. Initial-token relations cannot justify later waits
after a source-local arrival or observed generation has advanced that slot.

Do not certify arbitrary skipped-generation protocols from parity alone. Require
the local progression/handshake to establish the generation lift. Preserve the
candidate relation and its missing rule rather than silently choosing the most
recent matching parity. In D3 the handshake must also retain the completion and
reuse constraints that prevent overtaking.

Match ranks as equations between independent original source/target axes. Their
intersection supplies valid intervals; boundary-only matches are retained, not
expanded into full-period edges. For GEMM, ready matches the same logical round;
free-slot reuse matches three rounds earlier. For GQA, two consumers jointly
contribute 256 arrivals; the producer contributes 32 on ready barriers. The
initial named-barrier-1 arrival shifts the second consumer's subsequent stream
by one; the final unmatched nonblocking arrival is retained as pending.

## 5. Reviewed implementation sequence

1. D2a: exact issuer counts and ring-visit arithmetic, contracts and oracle tests.
   This is a reusable foundation, not a claimed barrier closure.
2. D2b: recursive ranked streams, prologue/body/epilogue composition and symbolic
   source/target equations. Validate every frozen GEMM/GQA addressed family.
3. D2c: arrival cohorts, initialized tokens, named and memory wait relations.
   Verify pinned example protocols and transfer the obligations to D3.

Each substage receives code review and a commit before the next. Refine the plan
and obtain review before adding semantic rules not described here. Keep existing
production behavior unchanged until the reviewed cutover.

## 6. Tests and acceptance

Use enumerated reference traces only in tests. Compare formula counts and ranks
for positive/negative slopes, non-coprime stride/modulus, shifted/negative loop
origins, zero trip counts and intervals spanning many complete ring cycles.
Exercise int8/int32 overflow before simplification, and opaque operands.

Contribution tests include nonzero role origins, partial warps, scope 32/64/128,
empty intervals, split-cell duplicates and unsupported multidimensional election.
Separate expected count from bytes, and unknown launch size from one thread.

Stream/cohort tests include multiple calls per iteration, initial arrivals,
repeated waits, independent arrays/slots, unequal segment lengths, two consumers,
same parity two cycles apart, free-slot initial tokens, shifted previous-V
expressions, nested loops and coherent alternative paths. No cross-role source
order edge may be synthesized. Inspect the frozen GEMM/GQA protocols explicitly;
GELU/Sum must not acquire spurious rendezvous dependencies.

Run the existing 516 tests with each integrated substage. Record elapsed time and
show that increasing a loop trip count does not increase the number of symbolic
event families. D2 success is source-qualified relations and retained obligations;
D3 and four-example end-to-end numerical acceptance remain separate requirements.

## 7. D2a validation

The independent plan review required original active-set election and explicit
FloorMod/allocation-range boundaries; both are incorporated above. R2 passed
548 regression tests in 68.57 seconds. Independent review passed 134 focused
tests in 38.90 seconds and 500 additional randomized prefix-oracle comparisons.
Its remaining finding was that an axis must be the original structural object
owned by the effective domain, not merely a matching Var in an analyzer range.

R3 adds that identity check and four negative cases (missing axis, changed source,
changed origin and changed execution kind). Independent final review passed all
36 arithmetic tests in 0.61 seconds, with no remaining D2a blocker. The clean
full R3 regression passed 552 tests in 84.88 seconds, with no skips.
D2b/c remain unapproved.
