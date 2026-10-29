# WS control binding and recurring handoff preparation

## Purpose and scope

Starting point: `07ed58a`. Repair three independently owned gaps without adding
a second parser: demanded local control values in structure, conditional thread
membership in structure/P1, and barrier-associated loop selection in P1. P2
generation, contribution counts, dependency distances and backend WS scheduling
remain outside this stage. Existing ordered source structure remains authoritative.

## 1. Demanded local control values

Extend the existing single-cell integer/bool definition rule to `local` storage,
not only `local.var`. Require a one-element view, zero element offset and a
resolved zero index; preserve exact view identity, effect invalidation, joins and
definition-time references. This does not evaluate arbitrary tensor contents or
accumulators. Only an explicit consumer query follows definitions.

Pass use-site structural predicates to the shared resolver as request-local
assumptions. A resolved condition can select a reaching definition when implied
by those predicates; a false arm is handled symmetrically. Never treat a default
branch choice as a proven predicate. Do not reuse current-iteration predicates
while evaluating another iteration through a loop override. Unknown effects,
aliases with different views, missing entries and unsupported recurrences retain
their reasons. All consumers may use this optional assumption interface.

Target: Shared Expert's local `t_klen[0] = 128`, guarded by the same path as its
later read, yields `k_iters = 2`. The evolving `gi` recurrence remains outside
the requested extension.

## 2. Membership conditional on execution

Partition conjunctive predicates into thread-related and thread-independent
terms using resolved coordinate identities. Thread partitioning uses the former;
the latter remains in the owning structure and operation execution predicates.
Do not solve `ki > 0` merely to identify the lanes in `tx % 32 == 0`.

Use existing disjoint thread-box occurrences rather than introducing a sparse
union encoded as an exact enclosing box. Thus the four issuing lanes retain
four singleton domains with distinct occurrence identities and the same source
operation. Add separate membership certainty and full-CTA membership fields;
retain `definite` and `full_cta` occurrence-sensitive semantics for existing
issue frontiers and synchronization consumers. WS identity and per-invocation
work counts consume conditional membership. Reports expose both kinds of
certainty, not proof that the operation runs on every iteration. Workload uses
the existing per-occurrence participation convention; it must not count the
128-thread envelope four times.

Mixed predicates such as `tx < ki` remain parameterized until P1 has a real
binding for `ki`. Representative cap16 coordinates are not real bindings.
Unknown conditions are not silently discarded. Apply the same separation during
P1 participant specialization; preserve every original guard for P2.

## 3. Handoff loop groups

Add a small P1 module under `scheduling_plan/ws/` that consumes WS roles,
addressed barrier references, associations and the contextual tree. It does not
rescan raw IR or derive new barrier generations.

For associated endpoints, locate containing role-local temporal loops. Exclude
an inner selector only when its owning equality defines its coordinate from an
outer coordinate (`s == k % S`, either operand order). Otherwise retain the
nearest temporal carrier and all enclosing loops, with an explicit structural
candidate basis. An enclosing Pipelined annotation alone cannot move the actual
handoff out of an inner loop. Preserve conflicting/non-selector multi-coordinate
patterns as specific diagnostics, rather than choosing the outermost variable.

In particular `k % S == s; arrive(bar[s])` retains `k` as carrier and `s` as
selector. An ancestor with its own associated events outside the core remains
a separate carrier candidate. Only a statically single-trip ancestor may be
classified as one-time enclosing context; retain its events as boundary events.
Nested recurring carriers are reported as a hierarchy needing P2 support, never
silently relabeled startup/drain. Loops without associated endpoints remain
ordinary loops independently of their annotations.

Build loop components using cross-role endpoint associations. Preserve endpoint
ownership, source role, source loop, all original headers, outer context and
candidate association indices. A group may have shifted minima or unequal
extents; report those facts for P2 instead of equating ordinal with barrier
generation. Multiple unrelated role-local loops are not an error. Multiple
active carriers of one role in the same ambiguous handoff component remain a
specific diagnostic rather than an arbitrary choice.

Only selected core loops receive role-local ordinals and protect their axes.
Ordinary preparation/drain loops outside cores retain their original temporal
nodes and annotations, including independent pipelined loops. Nested loops
inside a selected core continue through the existing full/cap16 preparation.
No ordinary loop or one-time synchronization disappears. Report both the complete
ordered tree and the handoff groups; P2 readiness remains explicitly pending.

## Validation and review

Independent plan review precedes implementation; independent code review follows.
Tests cover guarded local-cell reads, changed views/effects and false/missing
definitions; conditional lane membership, mixed conditions and workload totals;
the issue frontier must retain bypass predecessors when execution is conditional;
ordinary loops before/after handoff, nested slot selectors, distinct barrier
groups, mismatched extents and ambiguous repeated carriers.

Run four examples before directed and full scans. GEMM/GQA must preserve ordered
roles, symbolic main axes and sync operands; GELU/Sum latency must not regress.
Run directed Shared Expert, DeltaNet, GLA and Lightning cases. Finally freeze
source and scan the existing 273 cases through P1, separating entry/capture
failures, ordinary diagnostics and WS-specific diagnostics. Preserve previous
scan artifacts. Summarize remaining issues without unrelated hotfixes.

## Implemented contracts and review

Independent design and code reviews passed on 2026-10-29. `local` and
`local.var` one-cell controls share the definition inventory and resolver.
Request-local path assumptions may select a join; historical loop-state queries
disable those assumptions. Preserved WS branches register `preserve_domain` in
the query scenario, so they cannot be confused with missing selection data.

`ParticipantDomain.membership_definite` and `membership_full_cta` describe
membership conditional on execution. Existing `definite` and `full_cta` retain
their occurrence-sensitive meaning. WS grouping and per-invocation workload
binding/projection use conditional membership; issue frontiers retain the old
execution certainty. Reports expose both. An actual binding proving an inactive
occurrence produces an empty domain.

`scheduling_plan/ws/handoffs.py` produces `HandoffEndpoint` and `HandoffGroup`.
Every endpoint retains its source operation, role, carrier candidate, enclosing
loops, excluded selectors and selection basis. Each group retains prepared loop
references, roles, association indices and extent relation. Symbolic expression
identity is distinct from numerical equality. Unsupported association selection
and nested recurring carriers have specific diagnostics. The prepared tree still
owns all ordinary loops and boundary synchronization.

Four examples passed comparison against `ws-grouping-20261029-r1/accepted-examples`:
GEMM has two roles and one handoff group with 128 rounds per role; GQA has three
roles and one group, preserving the 64-round producer, shifted 63-round consumer
loops and inactive drain loops. Both P1 reports are complete. Their final WS
latency remains pending P2 implementation. GELU and Sum remain respectively
126.7032036458077 us and 43.63539435386268 us at residency 1.

Five targeted P1 cases are complete without local diagnostics: DeltaNet decode,
GLA decode, FP8 Lightning Indexer, Shared Expert Dense Down and Dense Gate Up.
The first two select the paired eight-round `kt` handoff loops, Lightning the
paired sixteen-round `nbn_i` loops. Each Shared Expert case selects three
two-round `ki` loops; the two consumers' lane sets are respectively
{128, 160, 192, 224} and {256, 288, 320, 352}. Their structural guards remain
attached. This does not solve the separate evolving `gi` protocol state.

Native test batches passed: 98 focused tests; 111 downstream/example regression
tests; 207 participant/query/view tests; 169 structure/selection tests. These
batches overlap and are not an additive unique-test count. The example comparator
records exact participant-count improvements separately when all cost formulas
and other existing fields are unchanged.

Evidence root: `/data/home/ang.gao/development/ws-control-handoff-20261029-r1/`.
Four-example artifacts are in `examples-r1/`, targeted reports in `targeted/`.
Full frozen P1 scan is in `full-scan/`; its final comparison is recorded below.
No GPU or NCU collection was performed.

### Final frozen P1 scan

All 273 cases completed in 824.80 seconds. Compared with the accepted grouping
baseline:

| Outcome | Previous | Current |
| --- | ---: | ---: |
| P1 complete without local diagnostics | 215 | 220 |
| P1 completed with local diagnostics | 37 | 32 |
| Entry/capture failure | 21 | 21 |
| Report generation failure | 0 | 0 |
| WS cases without local WS diagnostics | 24 | 29 |
| WS cases with local WS diagnostics | 12 | 7 |

Exactly the five targeted cases changed from limited to complete. Entry/capture
failure identities are unchanged. This is a P1 scan, not final latency coverage.
`comparison.json` in the evidence root preserves the case-level comparison.
The local source and frozen remote source/catalog agree on all 245 files:
`e976be2cd8c460d617734b6cc88970dbdabcd940ed467eb9cf5b6eca0f5a229d`.
The TileOPs snapshot is `ec7637d9bc886aceb861a4c99782ac9b42c614cf`.

Remaining local WS findings are retained without follow-on parser changes:

| Case | Remaining findings |
| --- | --- |
| `attention-dense-fp8-s8192` | Nested recurring handoff candidates, several carriers in a role, unresolved structural and operand guards |
| `attention-mha-paged-decode-nosplit-k8192` | Operand guards |
| `attention-paged-decode-nosplit-k8192` | Operand guards |
| `attention-sliding-varlen-s8192` | Operand guards |
| `moe-grouped-gemm-tight` | Participant membership, loop headers, nested handoff candidates, structural and operand guards |
| `unmapped-gqa-ws-persistent-causal-8192` | Nested handoff candidates, several carriers in a role, structural guards |
| `unmapped-gqa-ws-persistent-noncausal-8192` | Nested handoff candidates, several carriers in a role, structural guards |

Nested handoff candidates refer to recurring loops inside an existing WS scope;
they do not mean that the earlier false nested-WS-scope recognition returned.
The new selection retains these loop hierarchies instead of expanding a genuine
inner handoff into ordinary work. Their precise ownership/alignment remains to
be designed before P2 scheduling.

### Historical non-WS diagnostic regression at `bb3673c`

`argmax-cta-f16-8192x8192` and `argmin-cta-f16-8192x8192` each retain their previous
limited P1 status but increase `guarded_projection_pending` from 6 to 8 records.
Two numerical comparison branches change from `assumed_first` to
`preserve_domain`. Following the newly supported local integer cell reaches
`best_index`'s unsupported recurrence; `loop_state_rule_unavailable` carries loop
value provenance, which selection classifies as an execution-domain condition.

The WS-only scope decision supersedes the initial proposal to defer this regression.
[WS scope correction](ws-analysis-scope-plan.md) restores the ordinary query and
participant rules while retaining enhanced local-control interpretation inside
recognized WS occurrences. No variable-name or case-specific exception is used.
The two targeted cases return to six diagnostics with their baseline selection
records. These historical results remain above for comparison; the current scope
contract and subsequent validation are recorded in the linked plan.
