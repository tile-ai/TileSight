# Shared dependency approximation policy

This checkpoint documents the initial centralization. The current revision
retires semantic issue admission and separates handled assumptions from pending
requirements; see `p2-relation-decisions-and-reporting-plan.md`. P3 shares report
products, not the P2 dependency parser or a mandatory dependency solver.

Status: plan and implementation independently reviewed; frozen scan and
behavior-equivalence audits passed. See `pipeline-analysis-validation.md`.
Reference checkpoint: `5b7ec85`; see
`pipeline-analysis-validation.md` for the frozen 273-case scan.

## Purpose and ownership

Centralize decisions made when dependency facts remain unresolved after normal
analysis. Keep expression resolution, geometry, traversal, candidate discovery,
and state mutation in their existing owners. The policy must not rerun TIR
parsing or use an undifferentiated `opaque` flag.

P2 consumes P1 and produces same-round and relative-round event constraints.
P3 consumes the associated P1/P2 products and composes outer Sequence/Loop
regions. The reviewed P3 design does not infer dependencies between serial
regions or reconstruct whole-loop entry/exit relations. Shared policy means
shared decisions and provenance, not identical graph construction in both
passes. P3 mainly carries decisions and recognizes existing structural order.

P1 remains the owner of branch selection and conditional-value interpretation.
An adopted P1 choice is an input fact, not a choice to repeat in P2 or P3.
Dependency approximation must not change operation work, storage allocation,
or representative-loop cost weights.

## Proposed organization

Use `semantics/scheduling_plan/conservative/`:

| File | Responsibility |
| --- | --- |
| `contracts.py` | Typed requests, decisions, rule identifiers and assumption references |
| `policy.py` | A deterministic `decide_dependency(request)` dispatcher and explicit rules |
| `reporting.py` | Shared detached decision projection for stage reports |

Keep the initial package small. Do not introduce a plugin registry, a second
solver, or separate P2/P3 policy implementations.

The first implementation uses relation-specific `MemoryRelation`,
`SourceCertainty`, `PositiveDistance`, and `ModelAssumption` facts. Endpoint,
scope, access and event identities remain on their owning relation rather than
being copied into every request. `decide_dependency()` returns immutable
decisions; `decide_occurrence()` preserves an existing occurrence choice.
`EventEdge.decisions` carries approximation provenance without changing the edge
key or its existing reasons. Scope reports include a shared policy summary.
P3 has no placeholder invocation before its composition implementation exists.

Conceptual request fields:

```text
DependencyRequest
  scope / relation_kind / source / target / access_references
  events                       established source-ready and target-required events
  direction                    established | unresolved
  storage_relation             same | may_alias | disjoint | unresolved
  overlap / coverage           separate geometry results
  round_relation               same | exact | positive_unresolved | unresolved
  issuer_relation              domains and known intersection/order
  occurrence                   source certainty and adopted model occurrence
  effective_domain             P1 segment and applicable round bounds
  structural_order             optional existing composition-order reference
  unresolved_facts             typed reasons, source locations and query references
```

Use a small common envelope with relation-specific payloads so impossible
combinations cannot silently qualify for a rule. Missing required information
returns a local unresolved decision; it does not refuse the whole kernel.

```text
DependencyDecision
  disposition                  emit_assumed | structurally_ordered | unresolved
  proposed_relation            event endpoints and optional relative distance
  state_effect                 retain | subtract_proven_covered_region
  rule_id / policy_version
  assumptions / unresolved_facts / source_references
```

Exact and disjoint results stay on the normal path. The caller applies a
decision to its own edge/state/composition product. The policy has no mutable
graph or region state and does not walk generated edges.

Source-certainty classification is also centralized for emitted exact relations;
only conservative decisions need additional edge provenance. Pure geometry
results remain outside the policy.

## Initial decision rules

| Situation | Decision | State consequence |
| --- | --- | --- |
| Established direction and events; possible alias/overlap remains unresolved | Emit an assumed RAW/WAR/WAW relation | Retain old regions unless independent geometry establishes coverage |
| P1 adopted a conditional write as occurring | Honor the modeled occurrence; mark dependence on that assumption | Subtract only the geometrically covered region |
| A positive recurrence candidate exists but its distance remains unresolved | Adopt distance 1 under the agreed model policy | Never use the substituted distance as a coverage or kill proof |
| Existing P3 serial composition already establishes the required order | Return the structural reference if a caller needs a decision record | Do not create inter-region dependency edges |
| A prerequisite required by the particular relation remains unresolved | Retain its existing local diagnostic | Do not fabricate a barrier, a completion event, or an ordering direction |

Prerequisites are relation-specific, not a new global eligibility gate. Memory
relations do not require a known issuer domain. Same-round issue relations
already allow uncertain occurrence when comparable physical domains overlap.
Cyclic issue closure retains its existing definite/invariant requirements.
This migration does not change any of these eligibility checks. The existing
`diagnose` and `one` distance modes remain explicit configurations of the same
policy; retiring duplicated decisions does not remove strict diagnostic mode.

Distance 1 is an explicit modeling substitution, not a universal conservative
latency bound. Zero/one-trip scopes have no cross-round relations. Apply the
effective P1 domain before requesting a recurrence decision.

Unknown addresses alone do not create dependencies on an external read-only
input. Candidate discovery still requires a possible conflicting access.
Repeated reads do not become RAW/WAR/WAW pairs merely because both addresses
are unknown. Unknown overlap and unknown ownership/participation are different
facts and must not share an implicit fallback.

## Reporting and retirement

For each relation, distinguish exact output, assumed output, and unresolved
output. Preserve the original query/geometry finding even when an assumed
relation was emitted, but present it as the reason for approximation rather
than an omitted relation. Inherited P1 findings remain separately attributed.

Deduplicate decisions by scope, relation kind, event endpoints, access identity,
round relation and rule. Multiple causes may share one edge. Reports retain
all causes without duplicating the edge. Do not conflate an empty diagnostic
list with full dependency coverage or end-to-end latency acceptance.

Migrate decisions currently embedded in `pipeline_state.py`,
`pipeline_recurrence.py`, and source-certainty propagation in the relation and
participant code. Keep geometry and state subtraction in their owners. Audit
the rendezvous paths separately: a conservative interpretation label is not
necessarily an unknown-fact fallback and must not weaken synchronization
semantics. Remove superseded local policy switches after migration; do not
maintain competing decision paths.

## Remaining findings after policy consolidation

These are findings from the reference scan, not predictions of a new pass rate.
The eight cases overlap across categories.

| Category | Representative cases | Disposition |
| --- | --- | --- |
| Effective segment not consumed by cyclic participation checks | Varlen and Paged Prefill | Integration correction: use P1 segment/domain; avoid cyclic requirements for one trip. This is not a fallback rule. |
| Quotient, symbolic extent and coordinate-equivalence support | Group Conv1D `k // 32`; NSA TopK symbolic copy extents and coordinate pairs | Address-model precision work. Unknown overlap may already emit assumed edges; preserve the precision gap. |
| Indirect input access and local state versions | Paged Prefill page tables; Grouped GEMM `m_start`; MoE inverse indices | Known-buffer address uncertainty can use the shared memory policy. Supplied-input indexing/version resolution remains a separate parser capability. |
| Issuer participation remains unresolved or varies between rounds | Grouped GEMM and some Paged Prefill findings | Needs a separate participation/order contract; an address-overlap assumption cannot supply it. First consume segment/context facts before deciding what is genuinely unknown. |
| Large approximate recurrence output | NSA TopK: 25,094 substitutions and 40,387 aggregate relations | Integration/performance question; stage-report completion does not establish backend scheduling scalability. |

Missing input contents may intentionally remain unknown. The current work does
not require reconstructing runtime tensor values or arbitrary state recurrences.
Explicit synchronization whose object/generation cannot be established remains
a local gap. This is a policy boundary, not a claim of an additional case count
in the current eight-case list. Deferred WS and capture/build failures remain
outside this milestone.

## Implementation sequence and acceptance

1. Agree on this contract and independently review it before implementation.
2. Centralize existing behavior first, with no new geometry or participation
   rules. Compare semantic edge keys, state frontiers and assumption provenance
   against the frozen checkpoint; report formatting may change deliberately.
3. Test rule boundaries: conflicting versus read-only accesses; unknown overlap
   versus known coverage; adopted versus source-proven writes; exact versus
   substituted distances; zero/one trips; missing direction/events; multiple
   reasons on one edge; and structural order without duplicate P3 edges.
4. Review the code, run the four example regressions and an ordinary Pipeline
   smoke test, then scan the fixed catalog. Separate stage completion from
   latency validation. Summarize remaining issues without post-scan hotfixes.
5. Handle effective-domain consumption and any selected address improvements
   as explicit follow-up changes. Continue P3 under its existing composition
   contract; do not add a whole-program dependency solver through this policy.
