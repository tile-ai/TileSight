# Whole-Source Transaction Association and Byte Obligations

Baseline: `ee0f35b`. Status: implemented, independently reviewed and validated.
This is Slice B2 of `middle-ir-transaction-handoff-plan.md`.

## 1. Objective

B1 assigns guarded barrier generations to participant-qualified references.
B2 joins those references at their original transaction source and produces
byte-obligation records. It does not infer completed bytes, returning waits,
protocol reachability or data-handoff edges.

Two distinctions govern the implementation:

- Several participant references can describe one original issued copy.
  Reference count is not issue count.
- A source family can execute many times. Its per-occurrence payload is not
  its total payload over a loop or a barrier generation.

Use existing inventories, participant partitions, effective domains, guarded
B1 associations and transaction amounts. No second traversal, global event
simulation, dynamic iteration enumeration or generic quantified solver.

## 2. Original source and issuer support

Group by the actual `CopyTransaction` or `ExplicitTransactionExpectation`
object in the input facts. Do not group by equal byte amounts, printed names,
barrier address alone or dataclass structural equality.

For each source retain its original effect/domain, original nonphysical axes,
address identity and relevant initialization epoch. Reference coordinates
must still refer to those actual source axes. An identically printed but
different variable is not a coordinate binding.

### 2.1 Implicit elected copies

Use the original contribution rule and original active set. The pinned rule
selects canonical warps according to the leader scope, then elects an active
lane in each selected warp. Do not assume the elected lane is lane zero or
the lowest lane, and never rerun election independently inside each cell.

The possible-issuer support is the original active lanes in the selected
warps. A required cell is one whose intersection with this support is
nonempty. Every possible issuer location must have a consistent generation
association for the original aggregate payload to use that association.
This is an issuer-coverage requirement, not a claim that every lane issues
or that every lane must complete the copy.

Derive this support from the same validated issuer interpretation used by
`sync_arithmetic.contribution()`. If a small shared issuer descriptor/helper
is needed, extract it there and preserve the existing count API and results.
Do not maintain two copies of leader-scope, multidimensional-launch or
split-active-set validation.

For the supported one-dimensional canonical rule, nonempty intersections
and coverage cardinalities use integer interval/modulo arithmetic. Do not
enumerate threads or warps. With period p in warp units, the possible-lane
prefix cardinality at a nonnegative thread coordinate n is
`floor(n / (32*p))*32 + min(n % (32*p), 32)`. Subtract prefix values at
interval endpoints after intersecting with the original active set.
Alignment is absolute, not rebased at a producer branch's first thread.
Do not sum cell-local eligible-warp counts: one selected warp can intersect
multiple cells while still electing only one issuer.

Preserve the existing rejection of uninterpreted
split elections as a local interpretation gap, not a new kernel admission.

### 2.2 Explicit expectations

An explicit expect executes on every participating thread in its effective
domain. Its support is that domain's physical box, not an elected subset.
Its original amount already includes the execution multiplicity when uniform.

### 2.3 Partition integrity

Use the full original participant partition to identify required cells, not
only cells having successful B1 references. Check actual axis identity,
nonoverlap and coverage over the relevant support. A missing reference in a
required cell must remain visible. A nonissuer-only cell must not block an
otherwise complete elected-source association.

If the support is not interpreted, retain the original source and its B1
references without creating an aggregate association. Empty source domains
or zero issuers do not produce positive obligations.

## 3. Guarded whole-source association

Process each address/slot/epoch separately, retaining the original symbolic
source coordinates and source applicability domain.

For a candidate generation expression g from a B1 alternative:

1. Retain that alternative's condition and the source address/slot condition.
2. For each required issuer cell, form the union of its B1 alternatives that
   agree with g on their own conditions.
3. Intersect those cell-coverage conditions and exclude regions in which
   an applicable established alternative disagrees with g. A reference's
   residual is missing knowledge, not a conflicting assignment; it must
   not veto another valid reference for the same original occurrence.
   Do not give one witness priority over another.
4. Keep the resulting guarded g relation and the references/witnesses from
   which it was obtained. Retain the uncovered source region separately.

This uses a finite number of source alternatives and cells, not a Cartesian
enumeration of dynamic occurrences. All expressions are checked under the
original source context and existing supported expression arithmetic.
Foreign coordinates or unresolved physical-coordinate dependence remain
local gaps rather than captured or substituted by name.

More explicitly, within one original record/address/slot/epoch and cell c:

```text
K_c(g) = OR(case.condition AND case.generation == g)
X_c(g) = OR(case.condition AND case.generation != g)
whole(g) = source_slot_domain AND candidate.condition
           AND every_required_cell(K_c(g))
           AND NOT any_required_cell(X_c(g))
source_residual = original_applicability AND NOT OR(whole_cases)
```

The unions include all correctly attributed references in that cell.
A residual of `None` on one reference is not an unconditional veto.
Preserve the original residuals and diagnostics, while the whole-source
residual is computed from the union above. Missing valid cases naturally
leave K false. Conversely, source/coordinate identity or partition gaps
are structural: a reference cannot mask an unlocated required source or
an uninterpreted issuer partition merely by offering a matching expression.

Equivalent alternatives are a set of ways to establish one association,
not several occurrences. Normalize equivalent expressions where the
existing context permits; preserving overlapping equivalent witnesses must
never duplicate an obligation or its bytes.

If different actual issuers can map to different generations at the same
source coordinates, retain that portion as unassociated in B2. Do not place
the entire aggregate payload in both generations, choose one, or invent a
per-cell share. Splitting such payloads would need a separately justified
issuer-specific amount contract.

Keep known source prefixes/branches when other regions are unresolved.
A failed universal coverage check must not erase all guarded associations.
Retain all inherited diagnostics independently of the usable relation.

## 4. Relational byte-obligation ledger

For each original source produce records with:

- Original transaction identity, original source effect and original domain.
- Original amount object, including per-issuer and aggregate bytes.
- The whole-source guarded address/generation relation and residual region.
- Obligation kind and original endpoint identity.
- Local diagnostics and the original interpretation's evidence level.

An implicit copy yields two distinct obligation kinds:

1. `expected_byte_addition`, using its implicit expect endpoint;
2. `completion_payload_obligation`, using its paired copy-completion endpoint.

An explicit expect yields only an `expected_byte_addition`. It adds to
implicit expectations; it neither overrides them nor pairs with an arbitrary
copy merely because the amounts are equal.

Each record refers to the source's original `aggregate_bytes` once per
dynamic source occurrence. Multiple generation alternatives, participant
cells and boundary witnesses never multiply that value. The expected and
completion records are two sides of synchronization accounting, not two
memory transfers; neither is added to the original operation workload.
The ledger contains one row per original source per obligation kind, not
one row per alternative. Its guarded cases belong to that row's relation.

Unknown amount or incomplete association remains a record, not zero bytes.
Known association and unknown amount may coexist. Different source copies
remain separate even when they have the same address, amount and generation.

The ledger is relational: it maps original dynamic source instances to
addressed generations. It does not yet collapse these relations to a scalar
per-generation sum. In particular, several loop instances mapping to one
generation are not counted as one static family. Later closure may use the
existing occurrence/count machinery for supported sums.

## 5. Central contracts and implementation layout

Keep records in `semantics/contracts.py`, and one bounded consumer in
`semantics/dependencies/transaction_obligations.py`. Proposed concepts:

- An issuer support description owned by the shared contribution interpreter.
- A source-level association retaining the original record, required cells,
  guarded generation alternatives, residual and gaps.
- An obligation retaining its original endpoint, amount and association.
- A result retaining the B1 input, source associations, obligations and gaps.

Use named records instead of untyped tuple protocols across modules.
Reuse participant-box and expression utilities. Extract geometric helpers
only where their meaning is genuinely shared; do not import WGMMA's
all-thread completion requirement as TMA issuer semantics.

Do not change B1 generation assignments, queue completion, memory progression,
payload conversion, work totals, Timing or production Program/report wiring.

## 6. Verification and acceptance

Focused tests must include:

1. A single elected warp split across several cells: one original aggregate,
   with all possible issuer locations covered, without cell-wise reelection.
2. A required cell missing a reference; overlapping/incomplete partitions;
   a nonissuer-only cell missing a reference.
3. Leader scopes of one and several warps, nonzero active-lane bounds,
   partial boundary warps and supported singleton y/z launch dimensions.
   Compare support/count arithmetic with an independent small-domain oracle.
4. Two elected warps having consistent associations; differing associations
   retain a residual without duplicating or arbitrarily dividing the amount.
5. Multiple equivalent boundary witnesses do not duplicate obligation rows.
   A missing-knowledge reference does not veto a valid same-source/cell
   alternative; a genuinely conflicting established case still does.
6. Disjoint source branches/slot residues may associate to different
   generations; overlap with a conflicting association remains unresolved.
   A same-cell conditional conflict removes only its overlap region, not
   the otherwise consistent source prefix or suffix.
7. Known prefix and unknown tail remain separate; missing amount does not
   destroy an otherwise known source association.
8. Explicit expect from many threads uses its own aggregate once and remains
   additional to implicit expectations.
9. Two copies with identical payload/address retain two original identities.
10. Distinct allocations, initialization epochs and same-name axes do not
    merge. Forged foreign coordinates are not silently captured.
11. Repeated source instances mapping to one generation remain relational,
    without static-family counting or dynamic enumeration.
12. Frozen GEMM preserves A/B per-occurrence amounts and floor(k/3) relations.
    Frozen GQA preserves half-Q generation zero and K/V floor(k/2), without
    reference-cell multiplication. GELU/Sum have no artificial obligations.
13. Billion-round inputs remain finite in source structure; no new work is
    added by the ledger and no completion is inferred from equal byte totals.

Run the full previous 874-test parser suite plus new tests in the pinned
remote environment. Record elapsed time and skips explicitly. Independently
review implementation and results before commit. The separate four-example
Program/analyze numerical and report acceptance remains outstanding.

## 7. Independent plan review

The independent reviewer approved the scope conditionally on replacing a
residual-based veto with proof-union semantics. Section 3 now states K/X
coverage and conflict conditions explicitly: unknown references are not
negative evidence, while established incompatible assignments retain their
actual conflicting region. Tests 5 and 6 cover both cases.

The review also confirmed original issuer support, absolute warp alignment,
potential-lane partition counting and one ledger row per source/kind.
Implementation and independent code review remain subsequent gates.

## 8. Implementation and validation checkpoint

`sync_arithmetic.issuer_support()` now owns the existing original-election
interpretation. `contribution()` retains its count interface and delegates to
that interpretation. Potential-lane cardinality is a separate query; it does
not replace elected-issuer multiplicity in transaction amounts.

`dependencies/transaction_obligations.py` joins addressed generation cases
over that support. Missing-knowledge references participate in diagnostics
but not in the conflict union. Required cells are derived independently from
the full partition. Each original source has one association and one ledger
row per obligation kind; all rows retain the original amount object.

R1 (`/tmp/transaction-obligations-r1.tw6vE6`) ran the new tests and existing
issuer/transaction/generation suites: **101 passed, 12 failed, 45.69 seconds**.
The new consumer used ordinary expression validation on B1 predicates
containing guarded count expressions (`Select`), incorrectly recording those
predicates as uninterpreted. The correction composes boolean/comparison
validation around the existing `safe_rank` arithmetic, without weakening
finite-width checks or changing the B1 assignments. A dedicated test retains
an unsafe intermediate even inside an otherwise true boolean condition.

R2 (`/tmp/transaction-obligations-r2.d1zdwL`) passed the expanded new suite:
**27 passed, no skips, 76.06 seconds**. Additional cases cover zero issuers,
one unassociated slot alongside a known slot, repeated source instances
mapping to one generation, and separate same-name barrier allocations.
Frozen GEMM/GQA retain original payloads and addressed generation relations;
GELU/Sum acquire no transaction obligations.

Independent code review passed. The separate focused execution passed
**27 tests in 75.08 seconds**, with no skips. An additional independent
probe used origin 5, nine iterations and three slots, with four conflict
thresholds across 14 in-domain/out-of-domain coordinates. All 56 checks
passed: only the conflicting slot/region became residual, missing-knowledge
copies did not erase valid associations, and one original explicit source
still produced one ledger row.

The full 874-test prior parser suite plus these 27 tests passed in the same
frozen R2 candidate: **901 passed, no skips, 410.44 seconds**.
These checks do not constitute production Program/report or numerical
latency acceptance.

## 9. Subsequent completion-observation boundary (precheck only)

Independent interface precheck recommends using the original per-occurrence
implicit expect/payload pairing before developing any general per-generation
sum or inverse-image engine. A subsequent slice may associate original
source and wait coordinates through allocation, slot, initialization epoch
and generation, retaining the wait-return endpoint explicitly.

It must also retain registration-before-publication evidence from B1, not
just match equal generation expressions. A coordinate condition alone is
not a completed transfer; the observation is conditional on the wait returning.

Explicit extra expectations, unknown amounts or completions, unassociated
regions and missing endpoints remain local obligations/gaps. Zero payload
does not establish whole-operation completion. Counter-range validity must
also be addressed: many source occurrences mapping to one generation cannot
be declared overflow-free merely because individual payloads match.

This is an interface precheck, not an approved implementation plan. It does
not establish liveness, source-buffer reuse or the final Program connection.
