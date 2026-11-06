# Logical work domains and finite WS boundary conversion

Status: independently reviewed, implemented and scanned, 2026-11-05. Four old
implicit count fallbacks are now explicit requirements; latency coverage is not
unchanged (see validation). Baseline `1dcf5ea` and
`requirements-strengthening-r2-full-scan`: 268 cases, 223 with latency, six
requirement-bearing cases. Persistent/MLA exclusions stay unchanged.

## Scope and order

1. Separate logical-element predicates from operation occurrence selection in
   workload preparation; carry an explicit logical count into WS binding.
2. Translate finite WS barrier generations into explicit boundary endpoints,
   without confusing generation numbers with pipeline iteration coordinates.
3. Independent implementation review, targeted examples, then full-corpus scan.
4. Inspect and classify remaining analyze failures after this validation; no
   backend hotfix or unsupported semantic expansion is included automatically.

Ordinary shared-value tracing, atomic return values, per-round workload averaging,
and persistent/MLA scalability remain deferred. P2 dependency solvers, P3 parsing,
backend APIs, and default branch policies are not rewritten.

## A. Predicate and workload contract

Three independent facts must remain distinct:

| Fact | Producer / specialization | Consumer |
| --- | --- | --- |
| Operation occurrence and temporal rounds | Structure/P1 context and WS workload round selection | Invocation count and operation activation |
| Physical actor membership | Existing structure/P1 participant domain | Dependency issuer relations and physical-thread work |
| Valid logical elements and access predicates | Structure context, specialized detached workload-domain query | Logical-element count; access predicates remain available to dependency analysis |

An element predicate must never be removed from structure, the operation,
operand/access provenance, or dependency inputs merely because workload counting
has consumed it. A count is not an actor domain and not proof of whole-buffer
overwrite. P3 and final tile binding consume prepared quantities and dependency
products; they must not reinterpret this predicate or discover a new WS route.

Extract the existing ordinary `_selected_logical_count` implementation into a
small common workload-domain module. Keep ordinary projection behavior covered
by its existing tests; reuse this numeric tool for WS, not a P2/P3 parser.
Expose a result with count, status, issues, and the element predicates/axis facts
that the query consumed. Conjunctions may separate by variable dependence;
mixed thread/element atoms or disjunctions are not silently factored. Unknown
element conditions retain an explicit local diagnostic.

WS round selection excludes only predicates accounted for by the logical-domain
contract; remaining occurrence/participant conditions retain existing handling.
Logical-domain evaluation uses prepared context, instance bindings, representative
CTA bindings and (when necessary) the current loop coordinate. It does not query
raw IR, trace new shared values, or replace the pipeline axis in dependency facts.
If a count varies on that axis, use the existing WS per-operation integration
path, bounded by its current budget; do not apply representative counts globally.

Pass the resulting `logical_count` / `logical_count_status` into `InstanceInput`
for `project_quantities`, using its existing logical-count consumption path.
Apply the selected count once, before instance weight and existing event work
partitioning. Zero selected elements produce zero work, not a missing identity.
Unresolved selection must not fall back to the full logical tile.

Review clarification: the detached domain result includes the residual
occurrence predicate view, not only the count. WS `select_rounds` consumes that
view without mutating the original operation/context. `project_quantities`
explicitly rejects an unresolved logical-count status rather than falling
through to the full source formula. Ordinary callers keep their existing public
projection interface. Report per-round count samples where integration is used.
Apply predicate polarity before splitting conjunctions: a negated conjunction
cannot be split into independent negated terms. Substitute bound coordinates
into symbolic axis minima/extents as well as predicates before counting. Lazy
operand guards keep their existing conservative semantics; do not strip them
merely for mentioning an element axis.

Report the selected logical-domain count and diagnostic provenance in the WS
work rows. Invocation count, effective element count and actor domain must be
separately inspectable. Do not emit `work_invocation_count_mismatch` merely
because source count is unknown; retain the originating unresolved requirement.

### Evidence and acceptance

Group Conv3D output: `loop=None`, CTA `(0,0,0)`, exact actor `[128,256)`, axes
`i,j in [0,64)`, predicate `i<32`. Source work currently has full `64*64`
formulas. Current `select_rounds` wrongly requires the element predicate to be
constant, so no invocation/byte quantity is emitted.

Expected: one operation invocation, 2048 logical elements, 4096 shared-read bytes
and 4096 global-write bytes per CTA; preserve the access guard and actor. Include
zero/full/partial domains, mixed predicates, nonzero CTA bindings and per-round
element bounds in tests. Verify ordinary partial logical-domain counts do not
change accidentally. A successful numeric quantity alone is insufficient.

## B. Finite WS generations and boundary placement

The solved P2 coordinate domain is authoritative about axis kind. A finite
generation index is not a loop iteration, even when numerically inside the
periodic interval. A relation to the last iteration does not make the finite
event recurrent.

Normalize finite flip occurrences at the WS periodic-conversion boundary before
template grouping. Split generation occurrences when they have separate
contribution/wait sites; preserve original flip ID, generation coordinate, phase,
relation provenance and an explicit pre/post placement per occurrence.
Determine placement from contribution endpoint placement and solved coordinate
domains, not kernel names, relation traversal order or an arbitrary peer. Multiple
generation occurrences must not collapse into a single simultaneous barrier.
If placement evidence conflicts or cannot be established, retain a local
requirement; do not invent a periodic event or erase dependencies.

The same normalization contract must work when role windows are equal and when
the C-only intersection path partitions pre/body/post. Finite domains may not
flow into `index_parts` as if they were temporal coordinates. Explicit placements
must survive operation-template and relation-template conversion. Recurrent
barriers still require the existing periodic coverage checks.

Review clarification: normalization runs before `partition_regions`, not only
before template grouping. Every finite generation has an explicit identity in
the grouping key; splitting event IDs alone is insufficient. Incoming body and
post contributions may complete in post when concrete post contribution evidence
exists; contradictory pre/post evidence remains unresolved. Keep coordinate
pairing and original generation provenance when converting to one-time domains.
Normalize before selector-control contraction, while original contribution
reasons and placements remain available. Contracted relations must retain the
normalized one-time domains, so generation indices never become round distances.

Boundary relations connecting the final body iteration to post operations remain
auditable. Existing serial preparation/drain assembly covers cross-region order;
post-region dependencies must preserve distinct named-barrier generations.
The unified `PipelinePlan` remains the sole P3 entry: no WS-specific P3 parser,
new program API, main-loop unroll or hand-tuned window is introduced.

### Evidence and acceptance

Sliding Varlen: both role loops run nine rounds. Named barrier ID 3, threshold
256, `flip:13` has two finite generations associated with two post-loop syncs.
P2 classifies it `finite_boundary`; template grouping sees a peer on round 8,
chooses body, then fails nine-round coverage. The two reported requirements are
this coverage failure and the consequential unmapped endpoint.

Tests must include two post generations, an incoming last-round relation,
finite pre seeding, unequal role windows, recurrent slot/phase groups, and
contradictory placement. Verify no loss of relation provenance, no merging of
distinct generations, and no weakened periodic coverage checks.

## Review and validation

Independent review before implementation checks predicate separation, symbolic
rounds, mixed domains, finite-generation multiplicity, and the unified P3 boundary.
Run relevant native TileLang tests on an isolated remote checkout, then independent
code review. Four examples (GEMM/GQA/GELU/Sum) must keep existing quantities and
latencies unless a separately explained correctness change is evidenced.

Run both target cases through staged preparation/table/analyze. Once targeted
checks pass, run the full corpus with existing persistent/MLA exclusions. Compare
against the frozen baseline: previous latency losses, changed quantities and
latencies, new requirements, failures, timeouts and stage runtimes. Report newly
reachable analyze failures separately from regressions. Document residual issues
and inspect analyze failures without silently changing their semantics.

### Execution record (2026-11-05)

Independent plan review approved after clarifying unresolved-count propagation,
round-sensitive recomputation and finite-generation normalization order.
Independent implementation review found no correctness blocker and approved the
full scan. Its requested unequal-window, broadcast/control-contraction and
unknown-invocation-count tests were added and passed.

The implementation changes workload projection and WS P2-to-PipelinePlan
projection only; P3 and the Program/analyze emitter are unchanged. Validation
and the subsequent analyze investigation are recorded in
[logical-domain-boundary-validation.md](logical-domain-boundary-validation.md).
