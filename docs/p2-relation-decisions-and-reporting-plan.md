# P2 relation decisions and report disposition

Status: design and implementation independently reviewed. Native regression:
264 passed in 4.80 seconds. Frozen snapshot `p2-treatment-20261027-r3` is in
example/catalog validation. No P3 parser reuse.

## Scope and baseline

The frozen `p2-diagnostics-20261027-r6` scan completed 273 cases: 252 P2
executions, 29 applicable cases / 34 scopes, 22 without local findings and
seven with findings. All 267 bundles passed the artifact audit. Detailed
comparison is still being checked; this is not a claim of end-to-end latency
acceptance. Preserve this snapshot and its findings as the next comparison base.

Structure, selection and workload precede P1. P2 consumes P1 instances and
produces local Pipeline relations. P3 will independently traverse those products
and compose Sequence/Loop plus P2 results. It must not reuse upstream parsers or
build another inter-region dependency graph. Shared report records are useful;
a shared P2/P3 dependency solver is not a requirement.
Workload is an independent product; the current stop-after-P2 route does not
run workload analysis. This change does not add a workload execution dependency.

## Retire semantic admission

Delete `assumption_eligible`, declaration-sized-box admission and the requirement
that an issue endpoint first join an invariant/admitted endpoint set. Do not
move these rejection conditions into an identically restrictive policy.

Participation queries remain factual: record original condition/query identity,
known physical range, occurrence certainty, effective-domain simplification,
coordinate dependencies and unresolved attribution. A failure to resolve a
fact must not prevent a structurally directed issue candidate from reaching
the relation policy. Known inactive P1 instances and zero/one-round recurrence
domains remain inapplicable; these are execution facts rather than admission.

For ordinary same-round sequence candidates and last-to-first next-round
candidates, decide issuer overlap centrally. Proven stable disjoint domains
need no issue edge. If overlap, occurrence or attribution cannot be established,
assume possible common issuers and modeled occurrence, and emit start-to-start
order with provenance. Cross-round candidates use distance one, qualified by
the loop domain. Unstable round-dependent boxes cannot prove disjointness across
rounds. Unknown physical boxes must remain in the issue frontier so later
relations can reach the policy. Uncertain candidates do not truncate previous
issuer frontiers as if they were definite.

This assumption applies only to issue relations. It does not change P1 paths,
memory subtraction, work quantities, thread counts, or barrier arrival counts.
Rendezvous completion still consumes independently established protocol facts;
an issue assumption is never a completion event. Unsupported synchronization
semantics remain local unresolved results, not a whole-kernel rejection.

Candidate direction is a structural contract: same-round candidates come from
P1 sequential flow, never sibling participant/guard branches visited in order.
Branches retain fork/join frontiers. Every cyclic candidate is source(k) to
target(k+1). Unknown boxes remain in both first and last frontiers; inability
to subtract a box must neither discard it nor make it replace older records.

## Report the treatment, not merely the original uncertainty

Introduce small detached treatment records with subject/access/endpoint identity,
purpose, disposition, rule, original reasons and output references. Preserve raw
source findings. Supported memory accesses with unresolved coordinates already
have a possible-region representation used by memory analysis; record that
treatment at projection, including read-only accesses which need no edge.
Do not manufacture a relation to make a diagnostic disappear. Missing access
effects or operation semantics remain unresolved. Classification is attached to
each access use, not a global diagnostic-code whitelist: one handled access must
not hide another unresolved use with the same reason.
The association includes purpose and scope; handling issue uncertainty must not
mark memory or workload uses of the same query resolved. Assumption completion
describes only registered P2 requirements; scalar/queue/WS capability limitations
and the existing partial relation-analysis designation remain explicit.

Relation results are exact, assumed, absent because proven disjoint/inactive, or
unresolved. Assumptions retain the original uncertainty and affected objects.
Memory-overlap findings already handled by an emitted relation remain source
records; unsupported semantics and actual missing products remain diagnostics.
Inherited structure/P1 findings are retained separately; P2 reports unresolved
deferred instances/regions where its actual input is missing, without treating
all upstream findings as new P2 blockers.

Update P2 JSON, Markdown/HTML, catalog projection, CSV and ledger together.
Expose unresolved counts, assumption/treatment counts and source-finding counts.
Use completion-with-assumptions for an applicable scope with no unresolved P2
requirements. Never label it exact; do not count adopted assumptions as blocking
diagnostics. Retain historical reports rather than retroactively changing them.

## Implementation and validation

1. Independently review this design before product edits.
2. Preserve the previously reviewed C checkpoint in Git, recording its frozen
   scan scope accurately. Implement relation policy and fact collection, then
   report disposition. Remove replaced helpers and tests for obsolete admission.
3. Test unknown attribution, varying/mixed thread predicates, unknown boxes,
   known disjoint domains, zero/one iterations, and issue/barrier separation.
   Test handled versus unresolved accesses sharing a diagnostic reason, read-only
   unknown addresses, inherited findings, and JSON/HTML/CSV/ledger agreement.
4. Independently review code. Run native tests and four main examples before
   the frozen catalog scan. Compare relation/event/distance changes, source
   identities, preserved raw findings and assumption provenance.
5. Summarize scan findings without post-scan product fixes. TopK relation-count
   optimization, P3 implementation, WS conversion and upstream parser repair
   remain outside scope.
